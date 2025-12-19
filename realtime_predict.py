import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np

# --- Konf ---
MODEL_WEIGHTS_PATH = 'best_model_weights.pth'
class_names = [
    'Black_Plate',
    'Brown_Capacitor',
    'Long_Capacitor',
    'Orange_Plate',
    'Pump_Head1',
    'Pump_Head2',
    'Short_Capacitor',
    'Silver_Plate',
    'UP15_60',
    'UPM2_15_70',
    'UPM4_15_70'
]
UNSURE_THRESHOLD = 0.80
CAMERA_INDEX = 0
PREDICT_INTERVAL = 30 # 1s intervals (camera capturing 30fps)

# --- ZOOM ---
ZOOM_MIN = 1.0
ZOOM_MAX = 4.0
INITIAL_ZOOM = 1.0

# UI panel
PANEL_W = 120
TRACK_PAD = 18
SLIDER_THICK = 6
KNOB_RADIUS = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def initialize_model(num_classes):
    # MobileNetV3 Small
    model_ft = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
    
    num_ftrs = model_ft.classifier[3].in_features
    model_ft.classifier[3] = nn.Linear(num_ftrs, num_classes)
    return model_ft

# Model loading
try:
    model_ft = initialize_model(len(class_names))
    model_ft.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device))
    model_ft = model_ft.to(device)
    model_ft.eval()
    print(f"Weights loaded successfully.")
except Exception as e:
    print(f"ERROR while trying to load weights: {e}")
    print("Cannot find 'best_model_weights.pth'.")
    exit()

# --- Transformations ---
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- HARDWARE ZOOM ---
def try_set_hardware_zoom(cap, zoom_factor):
    candidates = []
    if hasattr(cv2, 'CAP_PROP_ZOOM'):
        candidates.append(cv2.CAP_PROP_ZOOM)

    # Trying potentional IDs (backend-specific)
    candidates += [27, 0x11C, 0x119, 0x112]  # heuristika

    for pid in candidates:
        try:
            ok = cap.set(pid, float(zoom_factor))
            if ok:
                val = cap.get(pid)
                if val > 0:
                    return True
                return True
        except Exception:
            continue
    return False

# --- SOFTWARE ZOOM  ---
def apply_soft_zoom(frame, zoom_factor):
    if zoom_factor <= 1.0:
        return frame
    h, w = frame.shape[:2]
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    new_w = max(1, min(new_w, w))
    new_h = max(1, min(new_h, h))
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2
    crop = frame[y1:y1+new_h, x1:x1+new_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

# --- UI SLIDER values ---
class VerticalSliderState:
    def __init__(self, frame_w, frame_h):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.panel_w = PANEL_W
        self.track_pad = TRACK_PAD
        self.slider_thick = SLIDER_THICK
        self.knob_r = KNOB_RADIUS

        self.dragging = False
        self.value01 = (INITIAL_ZOOM - ZOOM_MIN) / (ZOOM_MAX - ZOOM_MIN)  # [0..1]
        self.hardware_zoom_ok = None
        self.last_applied_zoom = None

        # Track oblasti (vertikalna traka u panelu)
        self.update_geometry(frame_h)

    def update_geometry(self, frame_h):
        self.frame_h = frame_h
        self.track_top = self.track_pad
        self.track_bottom = frame_h - self.track_pad
        self.track_height = max(1, self.track_bottom - self.track_top)

    def value_to_zoom(self):
        return ZOOM_MIN + self.value01 * (ZOOM_MAX - ZOOM_MIN)

    def y_to_value(self, y_in_panel):
        # clamp
        y = max(self.track_top, min(y_in_panel, self.track_bottom))
        rel = 1.0 - (y - self.track_top) / self.track_height
        self.value01 = max(0.0, min(rel, 1.0))

    def draw_panel(self, h):
        panel = np.zeros((h, self.panel_w, 3), dtype=np.uint8)
        panel[:] = (30, 30, 40)

        cx = self.panel_w // 2
        cv2.line(panel,
                 (cx, self.track_top),
                 (cx, self.track_bottom),
                 (170, 170, 170),
                 self.slider_thick)

        # Knob position
        y_knob = int(self.track_top + (1.0 - self.value01) * self.track_height)
        cv2.circle(panel, (cx, y_knob), self.knob_r, (0, 200, 255), -1)

        # Tags and values
        zoom_val = self.value_to_zoom()
        cv2.putText(panel, f"Zoom {zoom_val:.2f}x", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "Up = +", (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(panel, "Down = -", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Border
        cv2.rectangle(panel, (0, 0), (self.panel_w - 1, h - 1), (60, 60, 80), 1)
        return panel

slider_state = None
frame_w_global = 0
frame_h_global = 0

def mouse_callback(event, x, y, flags, param):
    global slider_state, frame_w_global, frame_h_global
    if slider_state is None:
        return

    if x >= frame_w_global:
        x_in_panel = x - frame_w_global
        y_in_panel = y

        if event == cv2.EVENT_LBUTTONDOWN:
            slider_state.dragging = True
            slider_state.y_to_value(y_in_panel)
        elif event == cv2.EVENT_MOUSEMOVE and slider_state.dragging:
            slider_state.y_to_value(y_in_panel)
        elif event == cv2.EVENT_LBUTTONUP:
            slider_state.dragging = False

# --- Main func ---
def run_realtime_prediction():
    global slider_state, frame_w_global, frame_h_global

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}.")
        return

    # Setup callback
    window_name = 'Camera (Press Q for exit) + Zoom slicer'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    frame_count = 0
    last_pred_text = "Initialization..."
    color = (150, 150, 150)

    hardware_zoom_attempted = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # dims
        h, w = frame.shape[:2]
        frame_w_global = w
        frame_h_global = h

        # Initialize slicer
        if slider_state is None:
            slider_state = VerticalSliderState(w, h)
        else:
            slider_state.update_geometry(h)

        # Zoom state atm
        zoom_factor = slider_state.value_to_zoom()

        # Try harware zoom
        if not hardware_zoom_attempted and abs(zoom_factor - INITIAL_ZOOM) > 1e-3:
            ok = try_set_hardware_zoom(cap, zoom_factor)
            slider_state.hardware_zoom_ok = ok
            hardware_zoom_attempted = True
            if ok:
                print("Hardware zoom works.")
            else:
                print("Hardware zoom doesn't work.")

        if slider_state.hardware_zoom_ok:
            if (slider_state.last_applied_zoom is None) or (abs(slider_state.last_applied_zoom - zoom_factor) > 1e-3):
                try_set_hardware_zoom(cap, zoom_factor)
                slider_state.last_applied_zoom = zoom_factor
            frame_zoomed = frame
        else:
            # Software zoom
            frame_zoomed = apply_soft_zoom(frame, zoom_factor)

        frame_count += 1

        # Predict w intervals
        if frame_count % PREDICT_INTERVAL == 0:
            rgb_frame = cv2.cvtColor(frame_zoomed, cv2.COLOR_BGR2RGB)
            img_tensor = preprocess(rgb_frame).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model_ft(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]

                _, predicted_class_index = torch.max(outputs, 1)
                predicted_class = class_names[predicted_class_index.item()]
                confidence = probabilities[predicted_class_index.item()].item()

            color = (0, 255, 0) if confidence > UNSURE_THRESHOLD else (0, 165, 255)
            last_pred_text = f"{predicted_class} ({confidence*100:.1f}%)"
            print(last_pred_text)

        # Txt overlay
        cv2.putText(frame_zoomed, last_pred_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

        # Right panel
        panel = slider_state.draw_panel(h)
        canvas = np.concatenate([frame_zoomed, panel], axis=1)

        cv2.imshow(window_name, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_realtime_prediction()