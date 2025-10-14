import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import os
from datetime import datetime
import csv
import threading

# Load YOLOv8 pretrained model
model = YOLO("yolov8n.pt")

# Ensure folders and CSV exist
os.makedirs("detected_images", exist_ok=True)
csv_file = "detections_log.csv"
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Image_Path", "Objects"])

# Initialize Tkinter window
root = tk.Tk()
root.title("Object Detection System")
root.geometry("900x600")

# Notebook (Tabs)
notebook = ttk.Notebook(root)
notebook.pack(expand=True, fill="both")

# Helper function to set background image safely
def set_background(frame, image_path):
    try:
        bg_image = Image.open(image_path).resize((900, 600))
        bg_photo = ImageTk.PhotoImage(bg_image)
        label_bg = tk.Label(frame, image=bg_photo)
        label_bg.image = bg_photo
        label_bg.place(x=0, y=0, relwidth=1, relheight=1)
    except FileNotFoundError:
        frame.config(bg="lightgray")  # fallback color

# === Home Tab ===
home_tab = ttk.Frame(notebook)
notebook.add(home_tab, text="Home")
set_background(home_tab, "backgrounds/home_bg.jpg")

home_label = tk.Label(home_tab, text="Welcome to Object Detection System",
                      font=("Arial", 20, "bold"), pady=50, bg="white")
home_label.pack()

info_label = tk.Label(home_tab,
                      text="Choose 'Image Detection' to upload an image\n"
                           "or 'Webcam Detection' for live detection.\n\n"
                           "Press Q to stop webcam detection.",
                      font=("Arial", 12), bg="white")
info_label.pack()

# === Image Detection Tab ===
image_tab = ttk.Frame(notebook)
notebook.add(image_tab, text="Image Detection")
set_background(image_tab, "backgrounds/image_bg.jpg")

panel_img = tk.Label(image_tab)
panel_img.pack(pady=20)

def detect_objects(image_path):
    results = model(image_path)
    annotated_frame = results[0].plot()
    detected_classes = [model.names[int(cls)] for cls in results[0].boxes.cls]
    return annotated_frame, detected_classes

def upload_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if file_path:
        output, detected_classes = detect_objects(file_path)

        # Save detection result
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f"detected_images/detected_{timestamp}.jpg"
        cv2.imwrite(save_path, output)

        # Log to CSV
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, save_path, ", ".join(detected_classes)])

        # Convert for Tkinter
        image_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(image_rgb).resize((700, 500))
        imgtk = ImageTk.PhotoImage(img)

        panel_img.config(image=imgtk)
        panel_img.image = imgtk

btn_upload = tk.Button(image_tab, text="Upload Image", command=upload_image,
                       width=20, height=2, bg="lightblue")
btn_upload.pack()

# === Webcam Detection Tab ===
webcam_tab = ttk.Frame(notebook)
notebook.add(webcam_tab, text="Webcam Detection")
set_background(webcam_tab, "backgrounds/webcam_bg.jpg")

webcam_label = tk.Label(webcam_tab,
                        text="Press 'Start' to open webcam.\n"
                             "Press Q in webcam window to quit.",
                        font=("Arial", 12), bg="white")
webcam_label.pack(pady=20)

def start_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated_frame = results[0].plot()
        detected_classes = [model.names[int(cls)] for cls in results[0].boxes.cls]

        cv2.imshow("Webcam Detection (Press Q to Exit)", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            # Save last frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"detected_images/webcam_{timestamp}.jpg"
            cv2.imwrite(save_path, annotated_frame)
            with open(csv_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, save_path, ", ".join(detected_classes)])
            break

    cap.release()
    cv2.destroyAllWindows()

def run_webcam_thread():
    threading.Thread(target=start_webcam, daemon=True).start()

btn_webcam = tk.Button(webcam_tab, text="Start Webcam Detection",
                       command=run_webcam_thread, width=25, height=2,
                       bg="lightgreen")
btn_webcam.pack(pady=10)

# === History Tab ===
history_tab = ttk.Frame(notebook)
notebook.add(history_tab, text="Detection History")
set_background(history_tab, "backgrounds/history_bg.jpg")

canvas = tk.Canvas(history_tab, width=850, height=500)
scrollbar = ttk.Scrollbar(history_tab, orient="vertical", command=canvas.yview)
scrollable_frame = ttk.Frame(canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

def load_history():
    for widget in scrollable_frame.winfo_children():
        widget.destroy()
    
    if not os.path.exists(csv_file):
        return
    
    with open(csv_file, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        entries = list(reader)[-10:]  # show last 10 detections
        for timestamp, img_path, objects in reversed(entries):
            if os.path.exists(img_path):
                img = Image.open(img_path).resize((300, 200))
                imgtk = ImageTk.PhotoImage(img)
                
                frame = ttk.Frame(scrollable_frame, padding=10)
                frame.pack()
                
                label_img = tk.Label(frame, image=imgtk)
                label_img.image = imgtk
                label_img.pack()
                
                label_text = tk.Label(frame, text=f"Timestamp: {timestamp}\nObjects: {objects}")
                label_text.pack()

def clear_history():
    if os.path.exists(csv_file):
        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Image_Path", "Objects"])
        for widget in scrollable_frame.winfo_children():
            widget.destroy()
        messagebox.showinfo("History", "Detection history cleared.")

btn_refresh = tk.Button(history_tab, text="Refresh History", command=load_history,
                        width=20, height=2, bg="orange")
btn_refresh.pack(pady=10)

btn_clear = tk.Button(history_tab, text="Clear History", command=clear_history,
                      width=20, height=2, bg="red", fg="white")
btn_clear.pack(pady=5)

load_history()

# Run main loop
root.mainloop()