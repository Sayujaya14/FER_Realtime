from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
from fer import FER

app = Flask(__name__)
detector = FER(mtcnn=False)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_emotion():
    # Get image data from the POST request
    data = request.json['image']
    # Remove header (data:image/jpeg;base64,)
    image_data = base64.b64decode(data.split(',')[1])

    # Convert to numpy array and decode
    nparr = np.frombuffer(image_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Detect emotions
    results = detector.detect_emotions(frame)

    if results:
        emotions = results[0]["emotions"]
        dominant = max(emotions, key=emotions.get)
        confidence = emotions[dominant]
        return jsonify({"emotion": dominant, "confidence": f"{confidence*100:.1f}%"})
    else:
        return jsonify({"emotion": "No face detected", "confidence": "0%"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
