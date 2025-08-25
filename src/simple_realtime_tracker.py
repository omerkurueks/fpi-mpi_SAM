"""
SIMPLE Real-time 3D Tracker - NO COMPLEX MENUS!
Karmaşık seçim menüleri kaldırıldı - direkt RTSP ile çalışır!
"""

import cv2
import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class SimpleRealTime3DTracker:
    """Basit Real-time Tracker - Menü yok!"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """Basit başlatıcı"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        
        print("🚀 SIMPLE Real-time Tracker başlatılıyor...")
        print(f"🔗 RTSP: {rtsp_url}")
        print("🎯 MENÜ YOK - DİREKT ÇALIŞIR!")
        
        # Detector import
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ Detector hazır!")
        except Exception as e:
            print(f"❌ Detector hatası: {e}")
    
    def start(self):
        """Basit start - menü yok!"""
        print("\n📡 RTSP bağlantısı...")
        
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print("❌ RTSP bağlantı hatası!")
            print("🔧 Kontrol:")
            print(f"   - URL: {self.rtsp_url}")
            print("   - Kamera açık mı?")
            return
        
        print("✅ RTSP bağlantı başarılı!")
        print("🎯 Tracking başladı...\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame yok...")
                    continue
                
                self.frame_count += 1
                
                # Her 5 frame'de detection
                if self.frame_count % 5 == 0:
                    detections = self._detect(frame)
                    frame = self._draw(frame, detections)
                
                # Simple overlay
                self._overlay(frame)
                
                # Show
                cv2.imshow('SIMPLE 3D Tracker', frame)
                
                # Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save(frame)
                
        except KeyboardInterrupt:
            print("\n⏹️ Durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self._report()
    
    def _detect(self, frame):
        """Basit detection"""
        if not self.detector:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if not results:
                return []
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                detection_list.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf
                })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🔍 {len(detection_list)} tespit!")
            
            return detection_list
            
        except Exception as e:
            return []
    
    def _draw(self, frame, detections):
        """Basit draw"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            color = (0, 255, 0) if conf > 0.3 else (0, 255, 255)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def _overlay(self, frame):
        """Basit overlay"""
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Detections: {self.detection_count}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "SIMPLE MODE", 
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    def _save(self, frame):
        """Basit save"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/simple_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Saved: {filename}")
    
    def _report(self):
        """Basit report"""
        print(f"\n✅ SIMPLE tracking tamamlandı!")
        print(f"📹 Frame: {self.frame_count}")
        print(f"🔍 Detection: {self.detection_count}")
        if self.frame_count > 0:
            rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Rate: {rate:.1f}%")


def main():
    """Ana fonksiyon - MENÜ YOK!"""
    print("🎯 SIMPLE Real-time 3D Tracker")
    print("=" * 40)
    print("📺 IP: 192.168.150.59")
    print("🔑 admin:HeysemAI246")
    print("🚀 MENÜ YOK - DİREKT BAŞLAR!")
    print("📋 q=Çıkış, s=Kaydet")
    print("=" * 40)
    
    # Sabit RTSP URL - değiştirme
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Simple tracker
    tracker = SimpleRealTime3DTracker(rtsp_url)
    tracker.start()


if __name__ == "__main__":
    main()
