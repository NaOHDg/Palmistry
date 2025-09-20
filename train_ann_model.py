
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# --- CÁC THAM SỐ CẤU HÌNH (GIỮ NGUYÊN ĐỂ SO SÁNH) ---
DATASET_PATH = '/home/naoh/Documents/AI/Palmistry/Data'
IMAGE_WIDTH = 96
IMAGE_HEIGHT = 96
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
CHANNELS = 1 # Ảnh xám

TARGET_CLASSES = [
    'Left_thumb_finger', 'Left_index_finger', 'Left_middle_finger', 'Left_ring_finger', 'Left_little_finger',
    'Right_thumb_finger', 'Right_index_finger', 'Right_middle_finger', 'Right_ring_finger', 'Right_little_finger'
]

def load_data_from_folders(dataset_path, image_size, class_list):
    images = []
    labels = []
    class_map = {name: i for i, name in enumerate(class_list)}

    print("Bắt đầu quá trình tải dữ liệu...")
    print(f"Các lớp sẽ được tải: {class_list}")

    for class_name in class_list:
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_path):
            print(f"Cảnh báo: Thư mục cho lớp '{class_name}' không tồn tại. Bỏ qua.")
            continue
        
        print(f"Đang đọc ảnh từ thư mục: {class_name}")
        for image_name in os.listdir(class_path):
            image_path = os.path.join(class_path, image_name)
            
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) 
            
            if img is not None:
                img = cv2.resize(img, image_size)
                images.append(img)
                labels.append(class_map[class_name])
            else:
                print(f"Cảnh báo: Không thể đọc ảnh {image_path}. Bỏ qua.")

    return np.array(images), np.array(labels), class_list

images, labels, class_names = load_data_from_folders(DATASET_PATH, IMAGE_SIZE, TARGET_CLASSES)

if len(images) == 0:
    print("LỖI: Không có ảnh nào được tải. Vui lòng kiểm tra lại đường dẫn DATASET_PATH.")
else:
    print(f"\nĐã tải thành công {len(images)} ảnh.")
    # Chuẩn hóa và reshape dữ liệu
    images = images.astype('float32') / 255.0
    images = images.reshape(images.shape[0], IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS)
    
    # Chia tập dữ liệu
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    num_classes = len(class_names)
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    # --- BƯỚC 2: XÂY DỰNG MÔ HÌNH ANN ---
    print("\n--- Xây dựng mô hình ANN ---")
    model = Sequential([
        # Lớp Flatten để chuyển ma trận ảnh 96x96 thành vector 9216 phần tử
        Flatten(input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS)),
        
        # Các lớp Dense (Fully Connected)
        Dense(512, activation='relu'),
        Dense(256, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.summary()
    
    model.compile(optimizer=Adam(learning_rate=0.0001), 
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # --- BƯỚC 3: HUẤN LUYỆN MÔ HÌNH ANN ---
    print("\nBắt đầu huấn luyện mô hình ANN...")
    history = model.fit(x_train, y_train, 
                        epochs=15, 
                        batch_size=64, 
                        validation_data=(x_test, y_test))
    print("Huấn luyện hoàn tất.")

    # --- BƯỚC 4: ĐÁNH GIÁ VÀ LƯU TRỮ ---
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"\nĐộ chính xác của ANN trên tập kiểm tra: {test_acc:.4f}")

    # Lưu mô hình và tên lớp
    model.save('fingerprint_ann_model.h5')
    print("Đã lưu mô hình vào file 'fingerprint_ann_model.h5'")
    # Tên lớp không đổi, có thể ghi đè hoặc không cần lưu lại nếu đã có
    np.save('fingerprint_class_names.npy', class_names)
    print("Đã lưu danh sách tên các lớp vào file 'fingerprint_class_names.npy'")

    # --- BƯỚC 5: HIỂN THỊ ĐỒ THỊ KẾT QUẢ HUẤN LUYỆN ---
    plt.figure(figsize=(12, 5))
    
    # Đồ thị Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('ANN Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Đồ thị Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('ANN Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    # Lưu đồ thị ra file
    plt.savefig('ann_training_history.png')
    print("Đã lưu đồ thị lịch sử huấn luyện vào file 'ann_training_history.png'")
    plt.show()
