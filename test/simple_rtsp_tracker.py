"""
Simple RTSP Real-time 3D Tracker
Karmaşık menü yok, direkt IP kamera ile çalışır!
"""

import cv2
import numpy as np
import time
from datetime import datetime
import sys
import os

# Add src directory to path
sys.path.append('src')

class SimpleRTSP3DTracker:
    """Basit RTSP 3D Tracker - Menü yok, direkt çalışır!"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """Basit başlatıcı - sadece RTSP URL"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        
        print("🚀 Simple RTSP 3D Tracker başlatılıyor...")
        print(f"🔗 IP Kamera: {rtsp_url}")
        print("📋 Kontrollar: 'q'=Çıkış, 's'=Kaydet")
        
        # Enhanced detector import
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ 3D Metal Detector hazır!")
        except Exception as e:
            print(f"❌ Detector hatası: {e}")
            return
    
    def start(self):
        """Direkt başlat - menü yok!"""
        print("\n📡 IP kamera bağlantısı kuruluyor...")
        
        # RTSP bağlantısı
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Düşük latency
        
        if not cap.isOpened():
            print("❌ IP kamera bağlantısı BAŞARISIZ!")
            print("🔧 Kontrol et:")
            print(f"   - IP: {self.rtsp_url}")
            print("   - Kamera açık mı?")
            print("   - Ağ bağlantısı var mı?")
            return
        
        print("✅ IP kamera bağlantısı BAŞARILI!")
        print("🎯 Detection başlıyor...\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı...")
                    time.sleep(1)
                    continue
                
                self.frame_count += 1
                
                # Detection yap
                if self.frame_count % 5 == 0:  # Her 5 frame'de bir
                    detections = self._detect_objects(frame)
                    frame = self._draw_results(frame, detections)
                
                # Overlay bilgileri
                self._add_overlay(frame)
                
                # Göster
                cv2.imshow('Simple RTSP 3D Tracker', frame)
                
                # Kontroller
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_frame(frame)
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Simple RTSP tracking tamamlandı!")
            self._print_final_stats()
    
    def _detect_objects(self, frame):
        """Basit object detection"""
        if self.detector is None:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLO prediction
            results = self.detector.model.predict(pil_frame, conf=0.05, verbose=False)
            
            if len(results) == 0:
                return []
            
            # Supervision formatına çevir
            detections = sv.Detections.from_ultralytics(results[0])
            
            if len(detections) == 0:
                return []
            
            # Detection listesi oluştur
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                if conf >= 0.1:  # Minimum confidence
                    detection_list.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class': 'metal'
                    })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🔍 {len(detection_list)} nesne tespit edildi!")
            
            return detection_list
            
        except Exception as e:
            print(f"⚠️ Detection hatası: {e}")
            return []
    
    def _draw_results(self, frame, detections):
        """Detection sonuçlarını çiz"""
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Renk belirle
            if conf > 0.3:
                color = (0, 255, 0)  # Yeşil
            elif conf > 0.15:
                color = (0, 255, 255)  # Sarı
            else:
                color = (0, 165, 255)  # Turuncu
            
            # Bbox çiz
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Text
            text = f"Metal {conf:.3f}"
            cv2.putText(frame, text, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        return frame
    
    def _add_overlay(self, frame):
        """Overlay bilgileri ekle"""
        # Frame sayısı
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Detection sayısı
        cv2.putText(frame, f"Detections: {self.detection_count}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # RTSP Live
        cv2.putText(frame, "RTSP LIVE", 
                   (frame.shape[1]-150, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # IP
        cv2.putText(frame, "192.168.150.59", 
                   (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def _save_frame(self, frame):
        """Frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/simple_rtsp_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Frame kaydedildi: {filename}")
    
    def _print_final_stats(self):
        """Final istatistikler"""
        print("\n📊 BASIT RTSP TRACKER İSTATİSTİKLERİ")
        print("=" * 50)
        print(f"🔗 IP Kamera: {self.rtsp_url}")
        print(f"📹 Toplam frame: {self.frame_count}")
        print(f"🔍 Toplam detection: {self.detection_count}")
        if self.frame_count > 0:
            rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Detection oranı: {rate:.1f}%")
        print("=" * 50)


def main():
    """Ana fonksiyon - Menü yok, direkt çalış!"""
    print("🎯 Simple RTSP 3D Tracker")
    print("=" * 40)
    print("📺 IP Kamera: 192.168.150.59")
    print("🔑 Credential: admin:HeysemAI246")
    print("🚀 Menü yok - direkt başlıyor!")
    print("=" * 40)
    
    # RTSP URL - sabit
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Tracker oluştur ve başlat
    tracker = SimpleRTSP3DTracker(rtsp_url)
    tracker.start()


if __name__ == "__main__":
    main()
