"""
3D Keypoint Tracking Demo Script
Bu script sistemi test etmek ve örnek kullanımları göstermek içindir.
"""

import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def test_basic_3d_tracking():
    """Temel 3D tracking testi"""
    print("🧪 Temel 3D Tracking Testi Başlatılıyor...")
    
    try:
        from main_3d_enhanced import Enhanced3DMetalDetector
        
        # Detector'ı başlat
        detector = Enhanced3DMetalDetector()
        
        # Test görüntüsü kontrolü
        test_image = "data/fpi.jpeg"
        if not os.path.exists(test_image):
            print(f"❌ Test görüntüsü bulunamadı: {test_image}")
            return False
        
        print(f"📷 Test görüntüsü: {test_image}")
        
        # 3D tracking ile tespit
        object_poses, output_path, detailed_report = detector.detect_with_3d_tracking()
        
        if object_poses:
            print(f"✅ Test başarılı! {len(object_poses)} nesne için 3D tracking yapıldı.")
            print(f"📁 Sonuç dosyası: {output_path}")
            return True
        else:
            print("⚠️  Test görüntüsünde ROI içerisinde nesne bulunamadı.")
            return False
            
    except Exception as e:
        print(f"❌ Test hatası: {e}")
        return False

def test_keypoint_detection():
    """Keypoint detection testi"""
    print("\\n🎯 Keypoint Detection Testi Başlatılıyor...")
    
    try:
        from keypoint_3d_tracker import KeypointDetector
        import cv2
        
        # Test görüntüsü yükle
        test_image = "data/fpi.jpeg"
        if not os.path.exists(test_image):
            print(f"❌ Test görüntüsü bulunamadı: {test_image}")
            return False
        
        image = cv2.imread(test_image)
        
        # ROI crop
        roi_bbox = [235, 1010, 780, 1241]
        x1, y1, x2, y2 = roi_bbox
        image_crop = image[y1:y2, x1:x2]
        
        # Keypoint detector
        detector = KeypointDetector()
        
        # Farklı yöntemlerle keypoint detection
        corner_kps = detector.detect_corner_keypoints(image_crop, roi_bbox)
        sift_kps = detector.detect_sift_keypoints(image_crop, roi_bbox)
        geometric_kps = detector.detect_geometric_keypoints(image_crop, roi_bbox)
        
        print(f"🔍 Corner keypoints: {len(corner_kps)}")
        print(f"🔍 SIFT keypoints: {len(sift_kps)}")
        print(f"🔍 Geometric keypoints: {len(geometric_kps)}")
        
        total_keypoints = len(corner_kps) + len(sift_kps) + len(geometric_kps)
        
        if total_keypoints > 0:
            print(f"✅ Keypoint detection başarılı! Toplam {total_keypoints} keypoint bulundu.")
            return True
        else:
            print("⚠️  Hiç keypoint bulunamadı.")
            return False
            
    except Exception as e:
        print(f"❌ Keypoint test hatası: {e}")
        return False

def test_3d_pose_estimation():
    """3D pose estimation testi"""
    print("\\n📐 3D Pose Estimation Testi Başlatılıyor...")
    
    try:
        from keypoint_3d_tracker import Pose3DEstimator, KeyPoint3D
        
        # Pose estimator
        estimator = Pose3DEstimator()
        
        # Test keypoint'leri oluştur
        test_keypoints = [
            KeyPoint3D(300, 1100, 50, 0.8, 0),
            KeyPoint3D(350, 1100, 45, 0.7, 0),
            KeyPoint3D(350, 1150, 40, 0.9, 0),
            KeyPoint3D(300, 1150, 55, 0.6, 0),
        ]
        
        test_bbox = (280, 1080, 370, 1170)
        
        # Pose estimation
        position, rotation = estimator.estimate_pose_from_keypoints(test_keypoints, test_bbox)
        
        print(f"📍 Tahmini 3D pozisyon: ({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f})")
        print(f"🔄 Tahmini 3D rotasyon: ({np.degrees(rotation[0]):.1f}°, {np.degrees(rotation[1]):.1f}°, {np.degrees(rotation[2]):.1f}°)")
        
        print("✅ 3D pose estimation testi başarılı!")
        return True
        
    except Exception as e:
        print(f"❌ 3D pose test hatası: {e}")
        return False

def test_motion_tracking():
    """Motion tracking testi"""
    print("\\n🚀 Motion Tracking Testi Başlatılıyor...")
    
    try:
        from keypoint_3d_tracker import Motion3DTracker, Object3DPose, KeyPoint3D
        import time
        
        # Motion tracker
        tracker = Motion3DTracker()
        
        # Test object pose'ları oluştur
        keypoints = [KeyPoint3D(300, 1100, 50, 0.8, time.time())]
        
        poses = [
            Object3DPose(
                position=np.array([300.0, 1100.0, 50.0]),
                rotation=np.array([0.0, 0.0, 0.0]),
                keypoints=keypoints,
                bbox=(280, 1080, 320, 1120),
                timestamp=time.time(),
                object_id=1
            ),
            Object3DPose(
                position=np.array([305.0, 1105.0, 52.0]),
                rotation=np.array([0.1, 0.0, 0.05]),
                keypoints=keypoints,
                bbox=(285, 1085, 325, 1125),
                timestamp=time.time() + 0.1,
                object_id=1
            ),
            Object3DPose(
                position=np.array([310.0, 1110.0, 54.0]),
                rotation=np.array([0.2, 0.1, 0.1]),
                keypoints=keypoints,
                bbox=(290, 1090, 330, 1130),
                timestamp=time.time() + 0.2,
                object_id=1
            )
        ]
        
        # Pose'ları ekle
        for pose in poses:
            tracker.add_object_pose(pose)
        
        # Motion analizi
        motion_vector = tracker.calculate_motion_vector(1)
        rotation_change = tracker.calculate_rotation_change(1)
        predicted_position = tracker.predict_next_position(1)
        
        if motion_vector is not None:
            print(f"🎯 Motion vector: ({motion_vector[0]:.2f}, {motion_vector[1]:.2f}, {motion_vector[2]:.2f})")
            print(f"🔄 Rotation change: ({rotation_change[0]:.3f}, {rotation_change[1]:.3f}, {rotation_change[2]:.3f})")
            print(f"🔮 Predicted next position: ({predicted_position[0]:.1f}, {predicted_position[1]:.1f}, {predicted_position[2]:.1f})")
            
            print("✅ Motion tracking testi başarılı!")
            return True
        else:
            print("⚠️  Motion tracking sonucu bulunamadı.")
            return False
            
    except Exception as e:
        print(f"❌ Motion tracking test hatası: {e}")
        return False

def create_demo_visualization():
    """Demo görselleştirme oluştur"""
    print("\\n🎨 Demo Görselleştirme Oluşturuluyor...")
    
    try:
        from keypoint_3d_tracker import Visualizer3D, Object3DPose, KeyPoint3D
        import time
        
        # Visualizer
        viz = Visualizer3D()
        
        # Demo object pose'ları
        demo_poses = []
        
        for i in range(3):
            keypoints = [
                KeyPoint3D(300 + i*50, 1100 + i*30, 50 + i*10, 0.8, time.time()),
                KeyPoint3D(350 + i*50, 1100 + i*30, 45 + i*10, 0.7, time.time()),
                KeyPoint3D(350 + i*50, 1150 + i*30, 40 + i*10, 0.9, time.time()),
                KeyPoint3D(300 + i*50, 1150 + i*30, 55 + i*10, 0.6, time.time()),
            ]
            
            pose = Object3DPose(
                position=np.array([325.0 + i*50, 1125.0 + i*30, 50.0 + i*10]),
                rotation=np.array([i*0.1, i*0.05, i*0.15]),
                keypoints=keypoints,
                bbox=(300 + i*50, 1100 + i*30, 370 + i*50, 1170 + i*30),
                timestamp=time.time(),
                object_id=i
            )
            
            demo_poses.append(pose)
        
        roi_bbox = [235, 1010, 780, 1241]
        
        # Görselleştirme oluştur
        viz.visualize_3d_scene(demo_poses, roi_bbox)
        
        # Demo motion tracking
        from keypoint_3d_tracker import Motion3DTracker
        motion_tracker = Motion3DTracker()
        
        for pose in demo_poses:
            motion_tracker.add_object_pose(pose)
        
        viz.visualize_motion_tracking(motion_tracker)
        
        # Kaydet
        demo_output = "output/demo_3d_visualization.png"
        os.makedirs("output", exist_ok=True)
        viz.save_visualization(demo_output)
        
        print(f"✅ Demo görselleştirme oluşturuldu: {demo_output}")
        return True
        
    except Exception as e:
        print(f"❌ Demo görselleştirme hatası: {e}")
        return False

def run_installation_check():
    """Kurulum kontrolü"""
    print("🔧 Kurulum Kontrolü Başlatılıyor...")
    print("=" * 50)
    
    required_packages = [
        ("numpy", "np"),
        ("opencv-python", "cv2"),
        ("PIL", "PIL"),
        ("matplotlib", "matplotlib.pyplot"),
        ("scipy", "scipy"),
        ("sklearn", "sklearn"),
        ("torch", "torch"),
        ("supervision", "supervision"),
        ("ultralytics", "ultralytics")
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            print(f"❌ {package_name} - EKSIK!")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\\n⚠️  Eksik paketler: {', '.join(missing_packages)}")
        print("\\n📦 Kurulum için:")
        print("pip install -r requirements.txt")
        return False
    else:
        print("\\n✅ Tüm gerekli paketler kurulu!")
        return True

def main():
    """Ana demo fonksiyonu"""
    print("🚀 3D Keypoint Tracking Demo")
    print("=" * 60)
    
    # Kurulum kontrolü
    if not run_installation_check():
        print("\\n❌ Önce eksik paketleri kurun!")
        return
    
    print("\\n🧪 Test Senaryoları Başlatılıyor...")
    print("-" * 40)
    
    # Test sonuçları
    test_results = {
        "keypoint_detection": test_keypoint_detection(),
        "3d_pose_estimation": test_3d_pose_estimation(),
        "motion_tracking": test_motion_tracking(),
        "demo_visualization": create_demo_visualization(),
        "basic_3d_tracking": test_basic_3d_tracking()
    }
    
    # Sonuç özeti
    print("\\n📊 TEST SONUÇLARI")
    print("=" * 60)
    
    for test_name, result in test_results.items():
        status = "✅ BAŞARILI" if result else "❌ BAŞARISIZ"
        print(f"{test_name.replace('_', ' ').title()}: {status}")
    
    success_count = sum(test_results.values())
    total_tests = len(test_results)
    
    print(f"\\n🎯 Genel Başarı Oranı: {success_count}/{total_tests} (%{(success_count/total_tests)*100:.1f})")
    
    if success_count == total_tests:
        print("\\n🎉 Tüm testler başarılı! Sistem kullanıma hazır.")
        print("\\n🚀 Çalıştırma Komutları:")
        print("   python src/main_3d_enhanced.py          # Temel 3D tracking")
        print("   python src/realtime_3d_tracker.py       # Real-time tracking")
    else:
        print("\\n⚠️  Bazı testler başarısız oldu. Lütfen hataları kontrol edin.")
    
    print("\\n📁 Çıktı dosyaları 'output/' klasöründe bulunabilir.")


if __name__ == "__main__":
    main()
