import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from PIL import Image
import numpy as np
import time
import os
from sklearn.metrics import f1_score 

data_dir = 'dataset'
num_epochs = 40
batch_size = 16  
learning_rate = 0.0001 

INPUT_SIZE = 224 

EARLY_STOPPING_PATIENCE = 10 
MIN_DELTA = 0.0001
NUM_CPU_WORKERS = 0

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Transform images ---
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.8, 1.0)), 
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# --- Loading images ---
print("\nLoading dataset...")
try:
    
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                      for x in ['train', 'val']}
except RuntimeError as e:
    print(f"Error: Check folder path: {data_dir}")
    raise e

dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], 
                                             batch_size=batch_size, 
                                             shuffle=True, 
                                             num_workers=NUM_CPU_WORKERS)
               for x in ['train', 'val']}

dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
class_names = image_datasets['train'].classes
num_classes = len(class_names)
print(f"Classes: {class_names}")
print(f"Num of samples: {dataset_sizes['train']} train, {dataset_sizes['val']} val")

# Weights calc
total_samples = dataset_sizes['train']
class_counts = [image_datasets['train'].targets.count(i) for i in range(num_classes)]
# Check division by 0
weights = [total_samples / (count * num_classes) if count > 0 else 0 for count in class_counts]
class_weights = torch.tensor(weights, dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# --- Model: MobileNetV3-Small ---
def initialize_model(num_classes):
    print("Initialization MobileNetV3-Small...")
    model_ft = models.mobilenet_v3_small(weights='IMAGENET1K_V1')

    for param in model_ft.parameters():
        param.requires_grad = False 
    
    for param in model_ft.classifier.parameters():
        param.requires_grad = True
        
    num_ftrs = model_ft.classifier[3].in_features
    model_ft.classifier[3] = nn.Linear(num_ftrs, num_classes)
    
    return model_ft

# --- Training ---
def train_model(model, dataloaders, criterion, optimizer, num_epochs=40):
    since = time.time()
    best_loss = float('inf') 
    patience_counter = 0 
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            all_labels = [] 
            all_preds = []

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) 

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} F1: {epoch_f1:.4f}')

            if phase == 'val':
                if epoch_loss < best_loss - MIN_DELTA: 
                    best_loss = epoch_loss
                    patience_counter = 0 
                    torch.save(model.state_dict(), 'best_model_weights.pth')
                    print("--> Loss improved. Saving model.")
                else:
                    patience_counter += 1
                
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n*** EARLY STOP ***")
            break
        print()

    time_elapsed = time.time() - since
    print(f'Training done in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Najbolji Loss: {best_loss:4f}')
    
    model.load_state_dict(torch.load('best_model_weights.pth'))
    return model

# --- Initialization ---
model_ft = initialize_model(num_classes)
model_ft = model_ft.to(device)

optimizer_ft = optim.Adam(model_ft.parameters(), lr=learning_rate, weight_decay=1e-4)

model_ft = train_model(model_ft, dataloaders, criterion, optimizer_ft, num_epochs=num_epochs)