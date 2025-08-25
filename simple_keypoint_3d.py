"""
Simple Keypoint 3D Detection - Basit keypoint ile 3D tespit
"""
import cv2
import numpy as np
import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.append('src')

def simple_keypoint_detection():
    """Basit keypoint ile 3D detection"""
    
    # RTSP URL - sabit
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    print("🚀 Simple Keypoint 3D Detection başlatılıyor...")
    print(f"🔗 IP Kamera: {rtsp_url}")
    
    # Enhanced detector import
    try:
        from main_3d_enhanced import Enhanced3DMetalDetector
        detector = Enhanced3DMetalDetector()
        print("✅ Enhanced detector hazır!")
    except Exception as e:
        print(f"❌ Detector hatası: {e}")
        return
    
    # RTSP bağlantısı
    print("📡 IP kamera bağlantısı kuruluyor...")
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("❌ IP kamera bağlantısı BAŞARISIZ!")
        return
    
    print("✅ IP kamera bağlantısı BAŞARILI!")
    print("🔍 Keypoint detection başlıyor... ('q' ile çıkış)")
    
    frame_count = 0
    detection_count = 0
    keypoint_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Frame alınamadı...")
                time.sleep(1)
                continue
            
            frame_count += 1
            
            # Metal detection yap
            try:
                from PIL import Image
                import supervision as sv
                
                # PIL formatına çevir
                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                
                # YOLOE prediction
                results = detector.model.predict(pil_frame, conf=0.05, verbose=False)
                
                if len(results) > 0:
                    # Supervision formatına çevir
                    detections = sv.Detections.from_ultralytics(results[0])
                    
                    if len(detections) > 0:
                        # Her detection için keypoint analizi
                        for i in range(len(detections.xyxy)):
                            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                            conf = float(detections.confidence[i])
                            
                            if conf >= 0.1:  # Minimum confidence
                                detection_count += 1
                                
                                # Metal bölgesini al
                                metal_roi = frame[y1:y2, x1:x2]
                                
                                if metal_roi.size > 0:
                                    # Keypoint detection
                                    gray = cv2.cvtColor(metal_roi, cv2.COLOR_BGR2GRAY)
                                    
                                    # Harris corner detection
                                    corners = cv2.goodFeaturesToTrack(
                                        gray, 
                                        maxCorners=30, 
                                        qualityLevel=0.01, 
                                        minDistance=8,
                                        blockSize=3
                                    )
                                    
                                    # Bbox çiz
                                    color = (0, 255, 0) if conf > 0.3 else (0, 255, 255)
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                                    
                                    # Keypoint'leri çiz
                                    if corners is not None:
                                        keypoint_count += len(corners)
                                        
                                        for corner in corners:
                                            px, py = corner.ravel()
                                            # Global koordinatlara çevir
                                            global_x = int(px + x1)
                                            global_y = int(py + y1)
                                            
                                            # Keypoint çiz
                                            cv2.circle(frame, (global_x, global_y), 3, (0, 255, 255), -1)
                                            cv2.circle(frame, (global_x, global_y), 5, color, 1)
                                        
                                        # Keypoint sayısını göster
                                        kp_text = f"KP: {len(corners)}"
                                        cv2.putText(frame, kp_text, (x2-80, y1-15), 
                                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                                        
                                        # 3D depth estimation (basit)
                                        depth_estimate = (x2-x1) * (y2-y1) / 10000  # Area based depth
                                        depth_text = f"D: {depth_estimate:.2f}"
                                        cv2.putText(frame, depth_text, (x1, y2+20), 
                                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                                    
                                    # Metal center
                                    center_x = (x1 + x2) // 2
                                    center_y = (y1 + y2) // 2
                                    cv2.circle(frame, (center_x, center_y), 8, (255, 0, 0), -1)
                                    
                                    # Text bilgiler
                                    text = f"Metal {conf:.3f}"
                                    cv2.putText(frame, text, (x1, y1-10), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                    
                                    print(f"🔍 Metal tespit edildi! Conf: {conf:.3f}, Keypoints: {len(corners) if corners is not None else 0}")
                
            except Exception as e:
                print(f"⚠️ Detection hatası: {e}")
            
            # Frame bilgileri
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {detection_count}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Keypoints: {keypoint_count}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            
            # Timestamp
            timestamp = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, timestamp, 
                       (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 3D KEYPOINT mode
            cv2.putText(frame, "3D KEYPOINT MODE", 
                       (frame.shape[1]-220, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Göster
            cv2.imshow('Simple Keypoint 3D Detection', frame)
            
            # Kontroller
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Frame kaydet
                timestamp_save = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"output/keypoint_3d_{timestamp_save}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📷 Keypoint frame kaydedildi: {filename}")
                
    except KeyboardInterrupt:
        print("\n⏹️ Durduruldu!")
        
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final rapor
        print("\n📊 KEYPOINT 3D FINAL RAPOR")
        print("=" * 50)
        print(f"📹 Toplam frame: {frame_count}")
        print(f"🔍 Toplam detection: {detection_count}")
        print(f"🎯 Toplam keypoint: {keypoint_count}")
        if frame_count > 0:
            detection_rate = (detection_count / frame_count) * 100
            print(f"📊 Detection oranı: {detection_rate:.1f}%")
        if detection_count > 0:
            avg_keypoints = keypoint_count / detection_count
            print(f"🎯 Ortalama keypoint/detection: {avg_keypoints:.1f}")
        print("✅ Keypoint 3D detection tamamlandı!")


if __name__ == "__main__":
    simple_keypoint_detection()
