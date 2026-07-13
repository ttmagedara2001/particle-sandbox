import cv2
import mediapipe as mp
import asyncio
import websockets
import json
import math

# --- INITIALIZE MEDIAPIPE HAND TRACKING GLOBALLY ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Active connected client pool
connected_clients = set()


async def track_and_broadcast(websocket):
    connected_clients.add(websocket)
    print("Browser connected successfully via WebSockets!")
    try:
        while websocket in connected_clients:
            await asyncio.sleep(1)
    finally:
        connected_clients.discard(websocket)


async def cv_loop():
    cap = cv2.VideoCapture(0)  # If window stays black, change 0 to 1 or 2
    prev_distance = 0.0

    print("Camera initialized! Hold up your hand to track...")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                await asyncio.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            data = {
                "zoom": 1.0,
                "rotateX": 0.0,
                "rotateY": 0.0,
                "scatter": False,
                "gesture": "IDLE (HOLDING POSITION)"
            }

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # --- ZOOM (pinch distance between thumb tip & index tip) ---
                    t = hand_landmarks.landmark[4]   # Thumb tip
                    i = hand_landmarks.landmark[8]   # Index finger tip
                    dist = math.hypot(i.x - t.x, i.y - t.y)
                    data["zoom"] = float(dist * 3.5)

                    # --- SCATTER (fast pinch-close velocity) ---
                    velocity = prev_distance - dist
                    if velocity > 0.15:
                        data["scatter"] = True
                    prev_distance = dist

                    # --- ROTATION (wrist position relative to frame centre) ---
                    wrist = hand_landmarks.landmark[0]
                    data["rotateX"] = float((wrist.x - 0.5) * 2.0)
                    data["rotateY"] = float((wrist.y - 0.5) * 2.0)

                    # ---------------------------------------------------------
                    # GESTURE CLASSIFICATION
                    # Priority order: scatter > zoom > rotation > idle
                    # ---------------------------------------------------------
                    gesture_name = "IDLE (HOLDING POSITION)"  # default fallback

                    if data["scatter"]:
                        gesture_name = "SCATTER PARTICLES (EXPLOSION)"

                    elif velocity > 0.01:
                        gesture_name = "ZOOMING OUT"
                    elif velocity < -0.01:
                        gesture_name = "ZOOMING IN"

                    elif data["rotateX"] > 0.15:
                        gesture_name = "ROTATING RIGHT"
                    elif data["rotateX"] < -0.15:
                        gesture_name = "ROTATING LEFT"
                    elif data["rotateY"] > 0.15:
                        gesture_name = "TILTING DOWN"
                    elif data["rotateY"] < -0.15:
                        gesture_name = "TILTING UP"

                    data["gesture"] = gesture_name

                    # Overlay gesture label on the OpenCV preview window
                    cv2.putText(
                        frame,
                        f"Gesture: {gesture_name}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 204),
                        2,
                        cv2.LINE_AA
                    )

                    break  # Only process first detected hand

            # Broadcast payload to every connected browser window
            if connected_clients:
                payload = json.dumps(data)
                await asyncio.gather(
                    *[client.send(payload) for client in list(connected_clients)],
                    return_exceptions=True
                )

            # Render local OpenCV preview window
            cv2.imshow("CV Tracking Engine Matrix", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            await asyncio.sleep(0.01)

    finally:
        cap.release()
        cv2.destroyAllWindows()


async def main():
    # Run the WebSocket server and the CV camera engine loop concurrently
    server = websockets.serve(track_and_broadcast, "127.0.0.1", 8765)
    await asyncio.gather(server, cv_loop())


if __name__ == "__main__":
    asyncio.run(main())