"""
RTSP IP Camera Direct Metal Detection
Direk IP kamera ile metal tespit sistemi
"""
                # Otomatik detection (0.5 saniyede bir)
                if current_time - last_detection_time > detection_interval:
                    raw_detections = self._detect_metal_objects(frame)
                    
                    # Detection stability check
                    stable_detections = self._get_stable_detections(raw_detections)
                    
                    frame = self._draw_detection_results(frame, stable_detections)
                    last_detection_time = current_timeort cv2
import numpy as np
import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.append('src')

class RTSPMetalDetector:
    """RTSP IP kamera ile direkt metal tespit"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """RTSP URL ile başlatıcı"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        self.roi_bbox = None
        
        # Detection stability için
        self.last_detections = []  # Son detectionları sakla
        self.detection_buffer_size = 5  # Son 5 detection'ı sakla
        self.stable_detections = []  # Stabil detectionlar
        
        print("🚀 RTSP Metal Detector başlatılıyor...")
        print(f"🔗 IP Kamera: {rtsp_url}")
        
        # Enhanced detector import ve başlatma
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ Metal detection sistem hazır!")
        except Exception as e:
            print(f"❌ Detection sistem hatası: {e}")
            return
    
    def start_detection(self):
        """RTSP kamera ile detection başlat"""
        print("\n📡 IP kamera bağlantısı kuruluyor...")
        
        # RTSP bağlantısı
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Latency azalt
        
        if not cap.isOpened():
            print("❌ IP kamera bağlantısı BAŞARISIZ!")
            print("🔧 Kontrol edilecekler:")
            print("   - IP adresi: 192.168.150.59")
            print("   - Kullanıcı: admin")
            print("   - Şifre: HeysemAI246")
            print("   - Kamera açık mı?")
            print("   - Ağ bağlantısı var mı?")
            return
        
        print("✅ IP kamera bağlantısı BAŞARILI!")
        
        # İlk frame ile ROI ayarla
        ret, first_frame = cap.read()
        if ret:
            self._setup_automatic_roi(first_frame)
            print(f"🎯 ROI otomatik ayarlandı: {self.roi_bbox}")
        
        print("\n📋 Real-time Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'r' - ROI ayarla")
        print("   'd' - Manual detection")
        print("   'a' - Analiz raporu")
        
        # Detection başlat
        last_detection_time = time.time()
        detection_interval = 0.5  # 0.5 saniyede bir detection (daha sık)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı, yeniden bağlanıyor...")
                    time.sleep(1)
                    continue
                
                self.frame_count += 1
                current_time = time.time()
                
                # Otomatik detection (2 saniyede bir)
                if current_time - last_detection_time > detection_interval:
                    detection_results = self._detect_metal_objects(frame)
                    frame = self._draw_detection_results(frame, detection_results)
                    last_detection_time = current_time
                
                # ROI çiz
                if self.roi_bbox:
                    self._draw_roi(frame)
                
                # Overlay bilgileri
                self._add_overlay_info(frame)
                
                # Göster
                cv2.imshow('RTSP IP Camera Metal Detection', frame)
                
                # Kontroller
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_frame(frame)
                elif key == ord('r'):
                    self._setup_manual_roi(frame)
                elif key == ord('d'):
                    print("🔍 Manuel detection yapılıyor...")
                    detection_results = self._detect_metal_objects(frame)
                    frame = self._draw_detection_results(frame, detection_results)
                elif key == ord('a'):
                    self._print_analysis()
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ RTSP detection tamamlandı!")
            self._print_final_analysis()
    
    def _setup_automatic_roi(self, frame):
        """Otomatik ROI ayarlama"""
        h, w = frame.shape[:2]
        
        # Frame'in ortasında %70'lik alan
        margin_x = int(w * 0.15)
        margin_y = int(h * 0.15)
        
        self.roi_bbox = [margin_x, margin_y, w - margin_x, h - margin_y]
    
    def _setup_manual_roi(self, frame):
        """Manuel ROI seçimi"""
        print("🎯 ROI seçmek için mouse ile alan çizin...")
        roi = cv2.selectROI("ROI Selection", frame, False)
        cv2.destroyWindow("ROI Selection")
        
        if roi[2] > 0 and roi[3] > 0:
            self.roi_bbox = [int(roi[0]), int(roi[1]), 
                           int(roi[0] + roi[2]), int(roi[1] + roi[3])]
            print(f"✅ Yeni ROI: {self.roi_bbox}")
    
    def _detect_metal_objects(self, frame):
        """Metal nesne tespiti"""
        if self.detector is None:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLOE prediction - Confidence threshold düşürüldü
            results = self.detector.model.predict(pil_frame, conf=0.05, verbose=False)
            
            if len(results) == 0:
                return []
            
            # Supervision formatına çevir
            detections = sv.Detections.from_ultralytics(results[0])
            
            if len(detections) == 0:
                return []
            
            # ROI filtresi (eğer ROI varsa)
            if self.roi_bbox:
                roi_detections = self.detector.filter_detections_by_roi(detections, self.roi_bbox)
                if len(roi_detections) > 0:
                    detections = roi_detections
            
            # Detection listesi oluştur
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                detection_list.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class': 'metal'
                })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🔍 {len(detection_list)} metal nesne tespit edildi!")
                for i, det in enumerate(detection_list):
                    print(f"   Metal {i+1}: confidence={det['confidence']:.3f}")
            
            return detection_list
            
        except Exception as e:
            print(f"⚠️ Detection hatası: {e}")
            return []
    
    def _draw_detection_results(self, frame, detections):
        """Detection sonuçlarını çiz"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Detection bbox - yeşil
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Confidence text
            text = f"Metal {conf:.2f}"
            cv2.putText(frame, text, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Metal center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), -1)
            
            # 3D tracking (eğer mümkünse)
            try:
                # Keypoint detection
                roi_frame = frame[y1:y2, x1:x2]
                if roi_frame.size > 0:
                    # Basit keypoint detection
                    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
                    corners = cv2.goodFeaturesToTrack(gray, 25, 0.01, 10)
                    
                    if corners is not None:
                        for corner in corners:
                            px, py = corner.ravel()
                            global_x = int(px + x1)
                            global_y = int(py + y1)
                            cv2.circle(frame, (global_x, global_y), 2, (0, 255, 255), -1)
                        
                        # Keypoint sayısı göster
                        kp_text = f"Keypoints: {len(corners)}"
                        cv2.putText(frame, kp_text, (x1, y2+20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)
            
            except Exception as e:
                pass  # Keypoint detection hatası görmezden gel
        
        return frame
    
    def _draw_roi(self, frame):
        """ROI çiz"""
        if self.roi_bbox:
            x1, y1, x2, y2 = self.roi_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ROI: {x2-x1}x{y2-y1}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    def _add_overlay_info(self, frame):
        """Overlay bilgileri ekle"""
        # Frame sayısı
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Detection sayısı
        cv2.putText(frame, f"Total Detections: {self.detection_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (frame.shape[1]-100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # IP Camera Live
        cv2.putText(frame, "IP CAMERA LIVE", 
                   (frame.shape[1]-150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # RTSP URL (kısaltılmış)
        url_text = "192.168.150.59"
        cv2.putText(frame, url_text, 
                   (10, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def _save_frame(self, frame):
        """Frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/rtsp_detection_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Frame kaydedildi: {filename}")
    
    def _print_analysis(self):
        """Anlık analiz raporu"""
        print("\n📊 ANLIK ANALİZ RAPORU")
        print("=" * 40)
        print(f"🔗 IP Kamera: {self.rtsp_url}")
        print(f"📹 Toplam frame: {self.frame_count}")
        print(f"🔍 Toplam detection: {self.detection_count}")
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Detection oranı: {detection_rate:.1f}%")
        print(f"🎯 ROI: {self.roi_bbox}")
        print("=" * 40)
    
    def _print_final_analysis(self):
        """Final analiz raporu"""
        print("\n📊 FINAL ANALİZ RAPORU")
        print("=" * 50)
        print(f"🔗 IP Kamera URL: {self.rtsp_url}")
        print(f"📹 Toplam işlenen frame: {self.frame_count}")
        print(f"🔍 Toplam metal tespiti: {self.detection_count}")
        
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Detection başarı oranı: {detection_rate:.1f}%")
        
        print(f"🎯 Kullanılan ROI: {self.roi_bbox}")
        print("✅ RTSP Metal Detection tamamlandı!")
        print("=" * 50)


def main():
    """Ana fonksiyon - Direk RTSP detection"""
    print("📡 RTSP IP Camera Metal Detection")
    print("=" * 50)
    print("🎯 IP Kamera: 192.168.150.59")
    print("👤 Kullanıcı: admin")
    print("🔑 Şifre: HeysemAI246")
    print("=" * 50)
    
    # RTSP URL
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Detector oluştur ve başlat
    detector = RTSPMetalDetector(rtsp_url)
    detector.start_detection()


if __name__ == "__main__":
    main()
