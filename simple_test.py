"""
Basit 3D Tracking Test
Sistemi hızlıca test etmek için basitleştirilmiş script
"""

import os
import sys

def test_imports():
    """Temel import testleri"""
    print("🔧 Import Testleri...")
    
    try:
        import numpy as np
        print(f"✅ Numpy {np.__version__}")
    except ImportError as e:
        print(f"❌ Numpy import hatası: {e}")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import hatası: {e}")
        return False
    
    try:
        from PIL import Image
        print("✅ PIL/Pillow")
    except ImportError as e:
        print(f"❌ PIL import hatası: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✅ Matplotlib")
    except ImportError as e:
        print(f"❌ Matplotlib import hatası: {e}")
        return False
    
    return True

def test_keypoint_detection():
    """Basit keypoint detection testi"""
    print("\n🎯 Keypoint Detection Basit Test...")
    
    try:
        import cv2
        import numpy as np
        
        # Test görüntüsü oluştur
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        
        # Basit köşe ekleme
        test_image[20:30, 20:30] = [255, 255, 255]
        test_image[70:80, 70:80] = [255, 255, 255]
        
        # ORB keypoint detection
        orb = cv2.ORB_create(nfeatures=50)
        keypoints, descriptors = orb.detectAndCompute(test_image, None)
        
        print(f"✅ ORB keypoints bulundu: {len(keypoints)}")
        
        # Corner detection
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=10, qualityLevel=0.01, minDistance=10)
        
        corner_count = len(corners) if corners is not None else 0
        print(f"✅ Corner detection: {corner_count} köşe bulundu")
        
        return True
        
    except Exception as e:
        print(f"❌ Keypoint detection hatası: {e}")
        return False

def test_3d_calculations():
    """3D hesaplama testleri"""
    print("\n📐 3D Hesaplama Testleri...")
    
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation as R
        
        # Basit 3D pozisyon
        position = np.array([100.0, 200.0, 50.0])
        print(f"✅ 3D Pozisyon: ({position[0]}, {position[1]}, {position[2]})")
        
        # Basit rotasyon
        rotation = R.from_euler('xyz', [0.1, 0.2, 0.3])
        euler_angles = rotation.as_euler('xyz', degrees=True)
        print(f"✅ 3D Rotasyon: ({euler_angles[0]:.1f}°, {euler_angles[1]:.1f}°, {euler_angles[2]:.1f}°)")
        
        # Motion vector
        motion_vector = np.array([5.0, 3.0, 1.0])
        magnitude = np.linalg.norm(motion_vector)
        print(f"✅ Motion Vector: magnitude={magnitude:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 3D hesaplama hatası: {e}")
        return False

def test_file_structure():
    """Dosya yapısı kontrolü"""
    print("\n📁 Dosya Yapısı Kontrolü...")
    
    # Test görüntüsü
    test_image = "data/fpi.jpeg"
    if os.path.exists(test_image):
        print(f"✅ Test görüntüsü mevcut: {test_image}")
    else:
        print(f"❌ Test görüntüsü eksik: {test_image}")
        return False
    
    # Çıktı klasörü
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✅ Output klasörü oluşturuldu: {output_dir}")
    else:
        print(f"✅ Output klasörü mevcut: {output_dir}")
    
    # 3D tracking çıktı klasörü
    tracking_dir = "output/3d_tracking"
    if not os.path.exists(tracking_dir):
        os.makedirs(tracking_dir)
        print(f"✅ 3D tracking klasörü oluşturuldu: {tracking_dir}")
    else:
        print(f"✅ 3D tracking klasörü mevcut: {tracking_dir}")
    
    return True

def test_image_processing():
    """Görüntü işleme testi"""
    print("\n🖼️  Görüntü İşleme Testi...")
    
    try:
        import cv2
        import numpy as np
        from PIL import Image
        
        # Test görüntüsü yükle
        test_image_path = "data/fpi.jpeg"
        if not os.path.exists(test_image_path):
            print(f"❌ Test görüntüsü bulunamadı: {test_image_path}")
            return False
        
        # OpenCV ile yükle
        cv_image = cv2.imread(test_image_path)
        if cv_image is None:
            print("❌ OpenCV ile görüntü yüklenemedi")
            return False
        
        print(f"✅ OpenCV image shape: {cv_image.shape}")
        
        # PIL ile yükle
        pil_image = Image.open(test_image_path)
        print(f"✅ PIL image size: {pil_image.size}")
        
        # ROI crop test
        roi_bbox = [235, 1010, 780, 1241]
        x1, y1, x2, y2 = roi_bbox
        
        if x2 < cv_image.shape[1] and y2 < cv_image.shape[0]:
            roi_crop = cv_image[y1:y2, x1:x2]
            print(f"✅ ROI crop başarılı: {roi_crop.shape}")
        else:
            print(f"⚠️  ROI bbox görüntü sınırlarını aşıyor")
        
        return True
        
    except Exception as e:
        print(f"❌ Görüntü işleme hatası: {e}")
        return False

def main():
    """Ana test fonksiyonu"""
    print("🧪 Basit 3D Tracking Test Paketi")
    print("=" * 50)
    
    # Test sonuçları
    tests = {
        "Import Testleri": test_imports(),
        "Dosya Yapısı": test_file_structure(),
        "Görüntü İşleme": test_image_processing(),
        "Keypoint Detection": test_keypoint_detection(),
        "3D Hesaplamalar": test_3d_calculations()
    }
    
    # Sonuçları özetle
    print("\n📊 TEST SONUÇLARI")
    print("=" * 50)
    
    success_count = 0
    for test_name, result in tests.items():
        status = "✅ BAŞARILI" if result else "❌ BAŞARISIZ"
        print(f"{test_name}: {status}")
        if result:
            success_count += 1
    
    print(f"\n🎯 Başarı Oranı: {success_count}/{len(tests)} (%{(success_count/len(tests))*100:.1f})")
    
    if success_count == len(tests):
        print("\n🎉 Tüm temel testler başarılı!")
        print("\n🚀 Sistem kullanıma hazır. Şimdi tam 3D tracking'i deneyebilirsiniz:")
        print("   python src/main_3d_enhanced.py")
    else:
        print(f"\n⚠️  {len(tests) - success_count} test başarısız oldu.")
    
    return success_count == len(tests)

if __name__ == "__main__":
    main()
