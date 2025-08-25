"""
RTSP Minimal Metal Detection Test
Sadece nesne tespitine odaklanmış basit test
"""

import cv2
import numpy as np
import sys
import os
from datetime import datetime

# Add src directory to path
sys.path.append('src')

def test_basic_detection():
    """Temel detection testi"""
    print("🔍 Temel Metal Detection Testi")
    print("=" * 40)
    
    try:
        # Enhanced detector import
        from main_3d_enhanced import Enhanced3DMetalDetector
        
        print("✅ Enhanced3DMetalDetector import edildi")
        
        # Detector oluştur
        detector = Enhanced3DMetalDetector()
        print("✅ Detector başlatıldı")
        
        # Test görüntüsü
        test_image_path = "data/fpi.jpeg"
        if os.path.exists(test_image_path):
            print(f"📷 Test görüntüsü yükleniyor: {test_image_path}")
            
            frame = cv2.imread(test_image_path)
            if frame is not None:
                print(f"✅ Test görüntüsü yüklendi: {frame.shape}")
                
                # Detection test
                try:
                    from PIL import Image
                    import supervision as sv
                    
                    # PIL formatına çevir
                    pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    print("✅ PIL formatına çevrildi")
                    
                    # YOLOE prediction
                    results = detector.model.predict(pil_frame, conf=0.1, verbose=True)
                    print(f"✅ YOLOE prediction yapıldı: {len(results)} result")
                    
                    if len(results) > 0:
                        print(f"📊 Detection sonuçları:")
                        result = results[0]
                        
                        if hasattr(result, 'boxes') and result.boxes is not None:
                            boxes = result.boxes
                            print(f"   - Boxes: {len(boxes)}")
                            for i, box in enumerate(boxes):
                                conf = float(box.conf)
                                print(f"     Box {i}: conf={conf:.3f}")
                        
                        # Supervision formatına çevir
                        detections = sv.Detections.from_ultralytics(result)
                        print(f"✅ Supervision detections: {len(detections)}")
                        
                        # ROI test
                        roi_bbox = [200, 500, 800, 1200]  # Test ROI
                        roi_detections = detector.filter_detections_by_roi(detections, roi_bbox)
                        print(f"✅ ROI filtrelemesi: {len(roi_detections)} detection")
                        
                        # Visualize
                        result_frame = frame.copy()
                        
                        # ROI çiz
                        x1, y1, x2, y2 = roi_bbox
                        cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        
                        # Detections çiz
                        if len(detections) > 0:
                            for i in range(len(detections.xyxy)):
                                x1_det, y1_det, x2_det, y2_det = detections.xyxy[i].astype(int)
                                conf = detections.confidence[i]
                                
                                # Detection bbox
                                cv2.rectangle(result_frame, (x1_det, y1_det), (x2_det, y2_det), (0, 255, 0), 2)
                                cv2.putText(result_frame, f"Metal {conf:.2f}", 
                                           (x1_det, y1_det-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Save result
                        output_path = f"output/detection_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        cv2.imwrite(output_path, result_frame)
                        print(f"📷 Sonuç kaydedildi: {output_path}")
                        
                        # Show result
                        cv2.imshow('Detection Test Result', result_frame)
                        print("Press any key to continue...")
                        cv2.waitKey(0)
                        cv2.destroyAllWindows()
                        
                    else:
                        print("⚠️ YOLOE hiç detection bulamadı!")
                        
                except Exception as e:
                    print(f"❌ Detection hatası: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print("❌ Test görüntüsü yüklenemedi!")
        else:
            print(f"❌ Test görüntüsü bulunamadı: {test_image_path}")
            
    except Exception as e:
        print(f"❌ Import hatası: {e}")
        import traceback
        traceback.print_exc()

def test_camera_detection():
    """Kamera ile detection testi"""
    print("\n📹 Kamera Detection Testi")
    print("=" * 40)
    
    try:
        from main_3d_enhanced import Enhanced3DMetalDetector
        
        detector = Enhanced3DMetalDetector()
        print("✅ Detector hazır")
        
        # Kamera aç
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Kamera açılamadı!")
            return
            
        print("✅ Kamera açıldı")
        print("📋 Kontroller:")
        print("   'd' - Detection yap")
        print("   's' - Frame kaydet")
        print("   'q' - Çıkış")
        
        frame_count = 0
        detection_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Basic info ekle
            cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {detection_count}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'd' for detection", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow('Camera Detection Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                print(f"🔍 Detection yapılıyor... Frame {frame_count}")
                
                try:
                    from PIL import Image
                    import supervision as sv
                    
                    # Detection
                    pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    results = detector.model.predict(pil_frame, conf=0.1, verbose=False)
                    
                    if len(results) > 0:
                        detections = sv.Detections.from_ultralytics(results[0])
                        detection_count += len(detections)
                        
                        print(f"✅ {len(detections)} nesne tespit edildi!")
                        
                        # Detections çiz
                        for i in range(len(detections.xyxy)):
                            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                            conf = detections.confidence[i]
                            
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                            cv2.putText(frame, f"Metal {conf:.2f}", 
                                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Sonuç göster
                        cv2.imshow('Camera Detection Test', frame)
                        cv2.waitKey(2000)  # 2 saniye göster
                    else:
                        print("⚠️ Hiç nesne tespit edilmedi!")
                        
                except Exception as e:
                    print(f"❌ Detection hatası: {e}")
                    
            elif key == ord('s'):
                filename = f"output/camera_test_{frame_count}_{datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📷 Frame kaydedildi: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n📊 Test Özeti:")
        print(f"   Toplam frame: {frame_count}")
        print(f"   Toplam detection: {detection_count}")
        
    except Exception as e:
        print(f"❌ Kamera detection hatası: {e}")
        import traceback
        traceback.print_exc()

def main():
    print("🧪 RTSP Metal Detection Debug")
    print("=" * 50)
    
    choice = input("Test seçin:\n1. Test görüntüsü ile detection\n2. Kamera ile detection\nSeçim (1-2): ").strip()
    
    if choice == "1":
        test_basic_detection()
    elif choice == "2":
        test_camera_detection()
    else:
        print("❌ Geçersiz seçim!")

if __name__ == "__main__":
    main()
