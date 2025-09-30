import cv2, time, datetime #image processing and computer vision , for delays,timestamps
import numpy as np #number calculations and arrays operations
from mylib.centroidtracker import CentroidTracker #custom class to track people using their positions
from mylib.trackableobject import TrackableObject #keep data of each object
from imutils.video import VideoStream, FPS #read live video from camera/url
import imutils #make image processing easier
from mylib.mailer import Mailer #Used to send email alerts
import dlib #for object tracking

# Load person detection model
#Loads a pre-trained model to detect objects include people
person_net = cv2.dnn.readNetFromCaffe("mobilenet_ssd/MobileNetSSD_deploy.prototxt",
                                      "mobilenet_ssd/MobileNetSSD_deploy.caffemodel")

#List of all classes the model can detect
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", 
           "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", 
           "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

# Load YOLOv3 for weapon detection
#Loads yolov3 model which you trained or download for weapon detection
weapon_net = cv2.dnn.readNet("yolo/yolov3_training_2000.weights", "yolo/yolov3_testing.cfg")
#define class name and assigns random colors and gets the output layers of yolo model
weapon_classes = ["Weapon"]
weapon_colors = np.random.uniform(0, 255, size=(len(weapon_classes), 3))
weapon_layer_names = weapon_net.getUnconnectedOutLayersNames()

# Initialize video stream
#connects to an ip camera or phone using HTTP and wait for 2 sec and starts the fps counter
vs = VideoStream(src="http://192.0.0.62:8080/video").start()
time.sleep(2.0)
fps = FPS().start()

# Trackers for people
#intialsize the person tracker and dictionary to store tracked 1 people and list of dlib trackers and count of frames processed and for person enter and exit
ct = CentroidTracker(maxDisappeared=40, maxDistance=50)
trackableObjects = {}
trackers = []
totalFrames, totalUp, totalDown = 0, 0, 0

#Reads the frame from video if empty exit the loop

while True:
    frame = vs.read()
    if frame is None:
        break
    #resize the frame for faster processing,convert it to RGB, get height and width ,rects store bounding boxes of people means[sx,sy,ex,ey]
    frame = imutils.resize(frame, width=600)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    (H, W) = frame.shape[:2]
    status = "Waiting"
    rects = []

    # ---------- PERSON DETECTION using  mobilenet---------

    #detect every 30th frame to reduce cpu load
    if totalFrames % 35 == 0:
        #set a variable to the current system state is detecting objects
        status = "Detecting"
        #store object trackers keep following,convert frame to blob which is special multi-dimensional array format require by cv module
        trackers = []
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (W, H), 127.5)
        #set processed blob as input to pre-trained neural network
        person_net.setInput(blob)
        #detections is a data structure containing all detected objects including their classes ,confidence scores, and bounding box coordinates
        detections = person_net.forward()

        #loop through detections 
        for i in np.arange(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            #if confidence is >40% class is a person
            if confidence > 0.44:
                class_id = int(detections[0, 0, i, 1])
                #Get bounding box and convert it to rectangle and start tracking 
                if class_id < len(CLASSES) and CLASSES[class_id] == "person":
                    box = detections[0, 0, i, 3:7] * np.array([W, H, W, H])
                    (startX, startY, endX, endY) = box.astype("int")
                    tracker = dlib.correlation_tracker()
                    rect = dlib.rectangle(startX, startY, endX, endY)
                    tracker.start_track(rgb, rect)
                    trackers.append(tracker)
    else:
        #in between detections just track existing people using dlib tracker
        for tracker in trackers:
            status = "Tracking"
            tracker.update(rgb)
            pos = tracker.get_position()
            rects.append((int(pos.left()), int(pos.top()), int(pos.right()), int(pos.bottom())))

    # Track centroids of each people
    #update centroid tracker with new bounding boxes,each get new id and center point we add logic to count people going up and down here
    objects = ct.update(rects)
    for (objectID, centroid) in objects.items():
        # Place your up/down tracking logic here if needed
        pass

    # ---------- WEAPON DETECTION ----------
    #prepare frame for YOLO pass it and get detections
    weapon_blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
    weapon_net.setInput(weapon_blob)
    outs = weapon_net.forward(weapon_layer_names)

    #Lists to store detection data
    weapon_boxes = []
    class_ids = []
    confidences = []

    #for each detection,if it is a weapon and confidence> 50% get box coordinates
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.55:
                center_x = int(detection[0] * W)
                center_y = int(detection[1] * H)
                w = int(detection[2] * W)
                h = int(detection[3] * H)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                weapon_boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    #Draw boxes and label weapon on the frame and also trigger alert here
    indexes = cv2.dnn.NMSBoxes(weapon_boxes, confidences, 0.5, 0.4)
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = weapon_boxes[i]
            label = weapon_classes[class_ids[i]]
            color = weapon_colors[class_ids[i]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"Weapon", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(frame, "ALERT: Weapon Detected!", (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ---------- Display Info ----------
    #show people count info entry/exit tracking can be added.
    cv2.putText(frame, f"People Entered: {totalDown} | Exited: {totalUp}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    #show the fina; result in a window and Esc or q to quit
    cv2.imshow("Unified Surveillance", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord("q"):
        break
    
    #cleanup update FPS,stop video stream  
    totalFrames += 1
    fps.update()

#close windows
vs.stop()
cv2.destroyAllWindows()
