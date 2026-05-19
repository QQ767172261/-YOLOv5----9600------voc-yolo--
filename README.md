如何训练这套——烟火检测数据集 9600张 烟雾火焰检测 带标注 voc yolo 实现可视化及评估![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2d04d1f2b38b41ac97e37fd67ae28db1.png)
烟火检测数据集 9600张 烟雾火焰检测 带标注 voc yolo
分类名:
(图片张数，标注个数)

smoke: (4391， 6023)
fire:(7979，13134)

总数: (9629， 19157)
总类(nc): 2类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8ea300d430654b65a90a992aba614740.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c08b8bd895764d5a8ae1801e4034a4e8.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6a7c3f97b6be41048c108d38e1f41744.png)
烟火检测数据集构建一个使用YOLOv5进行烟火检测的系统。以下是详细的步骤和完整的代码示例。

### 步骤概述
1. **安装依赖**
2. **准备数据集**
3. **配置YOLOv5**
4. **训练模型**
5. **评估模型**
6. **构建GUI应用程序**
7. **运行应用程序**

### 1. 安装依赖
首先确保你已经安装了必要的库，包括PyTorch、YOLOv5和其他相关库。

```bash
pip install torch torchvision opencv-python-headless matplotlib pillow PyQt5
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

### 2. 准备数据集
将你的数据集组织成YOLOv5所需的格式。假设你的数据集目录结构如下：

```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   └── ...
│   └── val/
│       ├── image1.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── image1.txt
    │   └── ...
    └── val/
        ├── image1.txt
        └── ...
```

每个图像文件对应一个标签文件，标签文件包含对象的类别ID和边界框坐标（x_center, y_center, width, height），归一化到[0, 1]范围。

### 3. 配置YOLOv5
创建一个`data.yaml`文件来定义数据集路径和类别信息。

```yaml
# dataset/data.yaml
train: ./images/train
val: ./images/val

nc: 2
names: ['smoke', 'fire']
```

### 4. 训练模型
使用YOLOv5训练模型。假设你已经在`yolov5`目录下。

```bash
python train.py --img 640 --batch 16 --epochs 50 --data ../dataset/data.yaml --cfg yolov5s.yaml --weights yolov5s.pt --name smoke_fire_detection
```

### 5. 评估模型
训练完成后，你可以使用以下命令评估模型性能。

```bash
python val.py --data ../dataset/data.yaml --weights runs/train/smoke_fire_detection/weights/best.pt --task test
```

### 6. 构建GUI应用程序
使用PyQt5构建一个简单的GUI应用程序，允许用户上传图像并查看检测结果。

#### GUI 应用程序

```python
[<title="Smoke and Fire Detection GUI using YOLOv5">]
import sys
import torch
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PIL import Image
import cv2

class SmokeFireDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Smoke and Fire Detection Using YOLOv5")
        self.setGeometry(100, 100, 800, 600)

        self.original_image_label = QLabel(self)
        self.detected_image_label = QLabel(self)
        self.upload_button = QPushButton("Upload Image", self)
        self.upload_button.clicked.connect(self.upload_image)
        self.process_button = QPushButton("Process Image", self)
        self.process_button.clicked.connect(self.process_image)
        self.process_button.setEnabled(False)

        layout = QVBoxLayout()
        layout.addWidget(self.original_image_label)
        layout.addWidget(self.detected_image_label)
        layout.addWidget(self.upload_button)
        layout.addWidget(self.process_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # Load pre-trained model
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/smoke_fire_detection/weights/best.pt')

    def upload_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "Images (*.png *.xpm *.jpg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            pixmap = QPixmap(file_name)
            self.original_image_label.setPixmap(pixmap.scaled(350, 350))
            self.process_button.setEnabled(True)

    def process_image(self):
        if hasattr(self, 'image_path'):
            image = Image.open(self.image_path).convert('RGB')
            results = self.model(image)

            detected_image = results.render()[0]
            detected_pixmap = QPixmap.fromImage(self.convert_to_qimage(detected_image))
            self.detected_image_label.setPixmap(detected_pixmap.scaled(350, 350))
        else:
            QMessageBox.warning(self, "Warning", "Please upload an image first.")

    def convert_to_qimage(self, pil_image):
        if pil_image.mode == "RGB":
            format = QImage.Format_RGB888
        elif pil_image.mode == "RGBA":
            format = QImage.Format_RGBA8888
        else:
            raise ValueError(f"Unsupported image mode: {pil_image.mode}")

        qimage = QImage(pil_image.tobytes(), pil_image.width, pil_image.height, format)
        return qimage

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SmokeFireDetectionApp()
    window.show()
    sys.exit(app.exec_())
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e689c1267f1147a9ae5b1cf9cb638c22.png)

### 解释
1. **安装依赖**：确保安装了所有必要的库。
2. **准备数据集**：按照YOLOv5的要求组织数据集。
3. **配置YOLOv5**：创建`data.yaml`文件定义数据集路径和类别信息。
4. **训练模型**：使用YOLOv5训练模型。
5. **评估模型**：评估训练好的模型性能。
6. **构建GUI应用程序**：
   - 创建主窗口和布局。
   - 添加按钮用于上传和处理图像。
   - 实现图像上传功能。
   - 实现图像处理功能，调用模型进行检测并显示结果。
7. **运行应用程序**：保存上述脚本到一个Python文件中，例如`smoke_fire_gui.py`，然后运行该脚本：

```bash
python smoke_fire_gui.py
```

