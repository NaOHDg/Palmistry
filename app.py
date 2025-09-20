import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
import tensorflow as tf

# --- KHỞI TẠO ỨNG DỤNG FLASK ---
app = Flask(__name__)

# --- CÁC THAM SỐ CHO MÔ HÌNH VÂN TAY ---
MODEL_PATH = 'fingerprint_ann_model.h5'
CLASS_NAMES_PATH = 'fingerprint_class_names.npy'
IMAGE_WIDTH = 96
IMAGE_HEIGHT = 96

# --- TẢI MODEL VÀ CLASS NAMES ---
# Sử dụng eager execution để tương thích tốt hơn trong môi trường web
tf.config.run_functions_eagerly(True)

try:
    model = load_model(MODEL_PATH)
    class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True)
    print(f"[*] Model '{MODEL_PATH}' và class names đã được tải thành công.")
    print(f"[*] Các lớp được nhận dạng: {class_names}")
except Exception as e:
    print(f"[!] Lỗi khi tải model hoặc class names: {e}")
    model = None
    class_names = []

# --- HÀM XỬ LÝ ẢNH VÂN TAY ---
def preprocess_image(image_bytes):
    """
    Hàm này nhận dữ liệu bytes của ảnh, chuyển thành ảnh xám,
    thay đổi kích thước và chuẩn hóa để phù hợp với đầu vào của model.
    """
    try:
        # Đọc ảnh từ bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        # Đọc ảnh ở chế độ grayscale
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        # Resize ảnh về kích thước mà model yêu cầu
        resized_img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))
        
        # Chuẩn hóa giá trị pixel về khoảng [0, 1]
        normalized_img = resized_img.astype('float32') / 255.0
        
        # Reshape lại ảnh để có channel dimension (batch_size, height, width, channels)
        input_img = normalized_img.reshape(1, IMAGE_HEIGHT, IMAGE_WIDTH, 1)
        
        return input_img
    except Exception as e:
        print(f"[!] Lỗi trong quá trình xử lý ảnh: {e}")
        return None

# --- CÁC ROUTE CỦA FLASK ---
@app.route('/', methods=['GET'])
def index():
    """Render trang chủ."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Nhận ảnh tải lên, xử lý, dự đoán và trả về kết quả dạng JSON.
    """
    if model is None:
        return jsonify({'error': 'Model is not loaded!'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            image_bytes = file.read()
            
            processed_image = preprocess_image(image_bytes)
            
            if processed_image is None:
                return jsonify({'error': 'Could not process the image.'}), 400

            # Dự đoán bằng model
            prediction = model.predict(processed_image)
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            predicted_class_name = class_names[predicted_class_index]
            
            print(f"[*] Dự đoán: {predicted_class_name}")

            # Trả về kết quả
            return jsonify({'prediction': str(predicted_class_name)})

        except Exception as e:
            print(f"[!] Lỗi khi dự đoán: {e}")
            return jsonify({'error': 'An error occurred during prediction.'}), 500

    return jsonify({'error': 'Unknown error'}), 500

# --- CHẠY ỨNG DỤNG ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)