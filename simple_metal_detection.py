"""
Simple RTSP Metal Detection - Direkt tespit, menü yok!
"""
import cv2
import numpy as np
import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.append('src')

def simple_rtsp_detection():
    """Basit RTSP metal detection - hiç menü yok!"""
    
    # RTSP URL - sabit
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    print("🚀 Simple Metal Detection başlatılıyor...")
    print(f"🔗 IP Kamera: {rtsp_url}")
    
    # Enhanced detector import
    try:
        from main_3d_enhanced import Enhanced3DMetalDetector
        detector = Enhanced3DMetalDetector()
        print("✅ Metal detection sistem hazır!")
    except Exception as e:
        print(f"❌ Detection sistem hatası: {e}")
        return
    
    # RTSP bağlantısı
    print("📡 IP kamera bağlantısı kuruluyor...")
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("❌ IP kamera bağlantısı BAŞARISIZ!")
        return
    
    print("✅ IP kamera bağlantısı BAŞARILI!")
    print("🔍 Metal detection başlıyor... ('q' ile çıkış)")
    
    frame_count = 0
    detection_count = 0
    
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
                        # Detection sonuçlarını çiz
                        for i in range(len(detections.xyxy)):
                            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                            conf = float(detections.confidence[i])
                            
                            if conf >= 0.1:  # Minimum confidence
                                detection_count += 1
                                
                                # Bbox çiz
                                color = (0, 255, 0) if conf > 0.3 else (0, 255, 255)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                                
                                # Text
                                text = f"Metal {conf:.3f}"
                                cv2.putText(frame, text, (x1, y1-10), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                
                                print(f"🔍 Metal tespit edildi! Conf: {conf:.3f}")
                
            except Exception as e:
                print(f"⚠️ Detection hatası: {e}")
            
            # Frame bilgisi
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {detection_count}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Timestamp
            timestamp = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, timestamp, 
                       (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # LIVE indicator
            cv2.putText(frame, "LIVE", 
                       (frame.shape[1]-80, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Göster
            cv2.imshow('Simple RTSP Metal Detection', frame)
            
            # Sadece 'q' ile çıkış
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n⏹️ Durduruldu!")
        
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final rapor
        print("\n📊 FINAL RAPOR")
        print("=" * 40)
        print(f"📹 Toplam frame: {frame_count}")
        print(f"🔍 Toplam detection: {detection_count}")
        if frame_count > 0:
            success_rate = (detection_count / frame_count) * 100
            print(f"📊 Detection oranı: {success_rate:.1f}%")
        print("✅ Detection tamamlandı!")


if __name__ == "__main__":
    simple_rtsp_detection()
