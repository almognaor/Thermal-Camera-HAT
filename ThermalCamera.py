#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import logging
import numpy as np
import cv2 as cv
from collections import deque

from smbus import SMBus
from spidev import SpiDev
from gpiozero import DigitalInputDevice, DigitalOutputDevice

from senxor.mi48 import MI48
from senxor.utils import data_to_frame
from senxor.interfaces import SPI_Interface, I2C_Interface

from ultralytics import YOLO

# ----------------------------------------------------
# Logging
# ----------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ThermalFireProject")

# ----------------------------------------------------
# Camera configuration
# ----------------------------------------------------
RPI_GPIO_I2C_CHANNEL = 1
MI48_I2C_ADDRESS = 0x40

RPI_SPI_BUS = 0
RPI_SPI_CE = 0
SPI_XFER_SIZE_BYTES = 160
MI48_SPI_SPEED = 31200000
MI48_SPI_MODE = 0

DATA_READY_PIN = "BCM24"
RESET_PIN      = "BCM23"
SPI_CS_GPIO    = "BCM7"

# ----------------------------------------------------
# Detection parameters
# ----------------------------------------------------
HOT_THRESHOLD_C      = 33.0
MIN_HOTSPOT_AREA     = 5
TEMP_SMOOTH_ALPHA    = 0.5

USE_GAUSSIAN         = True
GAUSS_KERNEL         = (3, 3)

DISPLAY_SIZE         = (320, 248)

# ----------------------------------------------------
# CLS model parameters
# ----------------------------------------------------
CLS_MODEL_PATH   = "/home/almogkarin/FinalProject/ThermalCamera/YOLO_CLS_MODEL/best.pt"
CLS_THRESHOLD    = 0.5
CLS_INPUT_SIZE   = 128

# ----------------------------------------------------
# Temporal voting parameters
# ----------------------------------------------------
TEMPORAL_WINDOW     = 5   # number of frames
TEMPORAL_MIN_FIRE   = 3   # votes required

# ----------------------------------------------------
# Reset handler
# ----------------------------------------------------
class MI48_reset:
    def __init__(self, pin):
        self.pin = pin

    def __call__(self):
        self.pin.on()
        time.sleep(0.00004)
        self.pin.off()
        time.sleep(0.05)

# ----------------------------------------------------
# Init camera
# ----------------------------------------------------
def init_camera():
    i2c = I2C_Interface(SMBus(RPI_GPIO_I2C_CHANNEL), MI48_I2C_ADDRESS)
    spi = SPI_Interface(SpiDev(RPI_SPI_BUS, RPI_SPI_CE),
                        xfer_size=SPI_XFER_SIZE_BYTES)

    spi.device.mode = MI48_SPI_MODE
    spi.device.max_speed_hz = MI48_SPI_SPEED
    spi.no_cs = True

    spi_cs = DigitalOutputDevice(SPI_CS_GPIO, active_high=False)
    data_ready = DigitalInputDevice(DATA_READY_PIN, pull_up=False)
    reset_pin  = DigitalOutputDevice(RESET_PIN, active_high=False, initial_value=True)

    cam = MI48([i2c, spi],
               data_ready=data_ready,
               reset_handler=MI48_reset(reset_pin))

    cam.set_fps(7)
    cam.enable_filter(f1=True, f2=True, f3=False)
    cam.start(stream=True, with_header=True)

    return cam, spi_cs

# ----------------------------------------------------
# CLS inference on ROI
# ----------------------------------------------------
def run_cls(roi_temp, model):
    start = time.time()

    img = cv.normalize(roi_temp, None, 0, 255, cv.NORM_MINMAX).astype("uint8")

    h, w = img.shape
    size = max(h, w)
    padded = np.zeros((size, size), dtype=np.uint8)
    padded[:h, :w] = img

    img = cv.resize(padded, (CLS_INPUT_SIZE, CLS_INPUT_SIZE),
                    interpolation=cv.INTER_NEAREST)
    img = cv.cvtColor(img, cv.COLOR_GRAY2RGB)

    result = model.predict(img, verbose=False)[0]
    fire_conf = float(result.probs.data[model.names_inv["fire"]])

    elapsed_ms = (time.time() - start) * 1000
    return fire_conf > CLS_THRESHOLD, fire_conf, elapsed_ms

# ----------------------------------------------------
# Main loop
# ----------------------------------------------------
def main():

    cam, spi_cs = init_camera()

    cls_model = YOLO(CLS_MODEL_PATH)
    cls_model.fuse()
    cls_model.names_inv = {v: k for k, v in cls_model.names.items()}

    if "fire" not in cls_model.names_inv:
        raise RuntimeError(f'Class "fire" not found in model.names: {cls_model.names}')

    cv.namedWindow("Thermal Fire Detection", cv.WINDOW_NORMAL)

    prev_frame = None
    fire_history = deque(maxlen=TEMPORAL_WINDOW)

    try:
        while True:
            cam.data_ready.wait_for_active()

            spi_cs.on()
            data, _ = cam.read()
            spi_cs.off()

            if data is None:
                continue

            temp = data_to_frame(data, cam.fpa_shape).astype(np.float32)

            if prev_frame is None:
                smooth = temp
            else:
                smooth = TEMP_SMOOTH_ALPHA * temp + (1 - TEMP_SMOOTH_ALPHA) * prev_frame
            prev_frame = smooth

            proc = cv.GaussianBlur(smooth, GAUSS_KERNEL, 0) if USE_GAUSSIAN else smooth

            t_min, t_max, t_mean = np.min(proc), np.max(proc), np.mean(proc)

            mask = (proc >= HOT_THRESHOLD_C).astype("uint8")
            num, _, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)

            boxes = []
            for i in range(1, num):
                x, y, w, h, area = stats[i]
                if area >= MIN_HOTSPOT_AREA:
                    boxes.append((x, y, w, h))

            disp = cv.normalize(proc, None, 0, 255, cv.NORM_MINMAX).astype("uint8")
            disp = cv.applyColorMap(disp, cv.COLORMAP_JET)
            disp = cv.resize(disp, DISPLAY_SIZE)

            status = "NORMAL"
            info = ""

            if len(boxes) == 0:
                fire_history.clear()

            for (x, y, w, h) in boxes:
                roi = proc[y:y+h, x:x+w]
                fire, conf, t_ms = run_cls(roi, cls_model)

                fire_history.append(1 if fire else 0)

                if sum(fire_history) >= TEMPORAL_MIN_FIRE:
                    status = "FIRE CONFIRMED"
                else:
                    status = "HOT OBJECT"

                sx = DISPLAY_SIZE[0] / proc.shape[1]
                sy = DISPLAY_SIZE[1] / proc.shape[0]
                x1, y1 = int(x * sx), int(y * sy)
                x2, y2 = int((x + w) * sx), int((y + h) * sy)

                cv.rectangle(disp, (x1, y1), (x2, y2), (0, 0, 0), 2)
                cv.putText(disp, f"{np.mean(roi):.1f}C",
                           (x1, y1 - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

                info = f"CLS conf={conf:.2f}  votes={sum(fire_history)}/{TEMPORAL_WINDOW}"

                if status.startswith("🔥"):
                    break

            cv.putText(disp, f"Min:{t_min:.1f} Max:{t_max:.1f} Mean:{t_mean:.1f}",
                       (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv.putText(disp, f"Threshold: {HOT_THRESHOLD_C:.1f}C",
                       (10, 40), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            if info:
                cv.putText(disp, info, (10, 60),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

            color = (0,255,0) if status == "NORMAL" else (0,0,255)
            cv.putText(disp, status, (10, 90),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv.imshow("Thermal Fire Detection", disp)

            if cv.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cam.stop()
        cv.destroyAllWindows()

# ----------------------------------------------------
if __name__ == "__main__":
    main()
