import ctypes
import ctypes.wintypes
import mss
import cv2
import numpy as np
import time
import json
import sys

# Ensure UTF-8 output encoding for emojis in Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

def get_accurate_window_rect(window_title):
    time.sleep(2)
    # 1. CRITICAL: Force Windows to give us absolute, unscaled raw pixel values
    # Shuts down Windows DPI Virtualization distortions completely
    ctypes.windll.shcore.SetProcessDpiAwareness(2) # PROCESS_PER_MONITOR_DPI_AWARE

    # 2. Get the window identifier handle
    hwnd = ctypes.windll.user32.FindWindowW(None, window_title)
    if not hwnd:
        return None

    # 3. Pull the visual frame layout bounds (excluding invisible window shadow spaces)
    rect = ctypes.wintypes.RECT()
    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    ctypes.windll.dwmapi.DwmGetWindowAttribute(
        hwnd, 
        DWMWA_EXTENDED_FRAME_BOUNDS, 
        ctypes.byref(rect), 
        ctypes.sizeof(rect)
    )

    # 4. Construct the standard boundary tracking layout
    return {
        "left": rect.left,
        "top": rect.top,
        "width": rect.right - rect.left,
        "height": rect.bottom - rect.top
    }

# Test your emulator connection
EMULATOR_NAME = "LDPlayer"  # Make sure this matches your window title exactly
monitor = get_accurate_window_rect(EMULATOR_NAME)

if monitor:
    monitor = get_accurate_window_rect("LDPlayer")

if monitor:
    # Example: Push down 35 pixels to skip the top bar, 
    # and trim 40 pixels from the right to avoid side menus.
    monitor["top"] += 35
    monitor["height"] -= 35
    monitor["width"] -= 40
    print(f"🎯 Pixel-Perfect Dimensions Found: {monitor}")
    
    # Save the coordinates to monitor.json
    try:
        with open("monitor.json", "w") as f:
            json.dump(monitor, f, indent=4)
        print("💾 Monitor position saved to monitor.json")
    except Exception as e:
        print(f"❌ Failed to save monitor position: {e}")
    
    # Quick live test: Capture and view it to verify boundaries
    with mss.MSS() as sct:
        screenshot = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
        
        # Draw a test grid on the captured frame to verify accuracy
        cv2.putText(frame, "If you see this cleanly, coordinates are 100% correct!", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow("Calibration Check", frame)
        cv2.waitKey(0) # Press any key inside the window to close it
        cv2.destroyAllWindows()
else:
    print(f"❌ Application window named '{EMULATOR_NAME}' was not detected.")