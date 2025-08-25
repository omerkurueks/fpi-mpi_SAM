"""
RTSP IP Camera Enhanced Metal Detection
Gelişmiş IP kamera ile metal tespit sistemi - Stability Improved
"""

import cv2
import numpy as np
import sys
import os
import time
from datetime import datetime

# Add src directory to path
sys.path.append('src')

class RTSPMetalDetector:
    """RTSP IP kamera ile gelişmiş metal tespit"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """RTSP URL ile başlatıcı"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        self.roi_bbox = None
        
        # Detection stability için
        self.last_detections = []  # Son detectionları sakla
        self.detection_buffer_size = 3  # Son 3 detection'ı sakla
        self.stable_detections = []  # Stabil detectionlar
        self.detection_threshold = 0.05  # Düşük threshold
        
        print("🚀 RTSP Enhanced Metal Detector başlatılıyor...")
        print(f"🔗 IP Kamera: {rtsp_url}")
        
        # Enhanced detector import ve başlatma
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ Enhanced metal detection sistem hazır!")
        except Exception as e:
            print(f"❌ Detection sistem hatası: {e}")
            return
    
    def start_detection(self):
        """RTSP kamera ile enhanced detection başlat"""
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
        
        print("\n📋 Enhanced Real-time Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'r' - ROI ayarla")
        print("   'd' - Manual detection")
        print("   'a' - Analiz raporu")
        print("   'c' - Detection buffer temizle")
        
        # Detection başlat
        last_detection_time = time.time()
        detection_interval = 0.3  # 0.3 saniyede bir detection (çok sık)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı, yeniden bağlanıyor...")
                    time.sleep(1)
                    continue
                
                self.frame_count += 1
                current_time = time.time()
                
                # Sürekli detection (çok sık)
                if current_time - last_detection_time > detection_interval:
                    raw_detections = self._detect_metal_objects(frame)
                    
                    # Detection stability check
                    stable_detections = self._get_stable_detections(raw_detections)
                    
                    # Frame'i güncelle
                    frame = self._draw_detection_results(frame, stable_detections)
                    last_detection_time = current_time
                
                # Her frame'de stable detections göster
                else:
                    if self.stable_detections:
                        frame = self._draw_detection_results(frame, self.stable_detections)
                
                # ROI çiz
                if self.roi_bbox:
                    self._draw_roi(frame)
                
                # Overlay bilgileri
                self._add_overlay_info(frame)
                
                # Göster
                cv2.imshow('RTSP Enhanced Metal Detection', frame)
                
                # Kontroller
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_frame(frame)
                elif key == ord('r'):
                    self._setup_manual_roi(frame)
                elif key == ord('d'):
                    print("🔍 Manuel enhanced detection yapılıyor...")
                    detection_results = self._detect_metal_objects(frame)
                    self.stable_detections = detection_results
                    frame = self._draw_detection_results(frame, detection_results)
                elif key == ord('a'):
                    self._print_analysis()
                elif key == ord('c'):
                    self._clear_detection_buffer()
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Enhanced RTSP detection tamamlandı!")
            self._print_final_analysis()
    
    def _get_stable_detections(self, new_detections):
        """Detection stability kontrolü"""
        # Yeni detections'ı buffer'a ekle
        self.last_detections.append(new_detections)
        
        # Buffer size'ı kontrol et
        if len(self.last_detections) > self.detection_buffer_size:
            self.last_detections.pop(0)
        
        # Minimum 2 detection varsa stability check yap
        if len(self.last_detections) < 2:
            self.stable_detections = new_detections
            return new_detections
        
        # Stable detections bul
        stable_list = []
        
        for det in new_detections:
            stability_count = 0
            
            # Son detections'larda benzer bbox var mı?
            for prev_detections in self.last_detections[:-1]:  # Son hariç
                for prev_det in prev_detections:
                    if self._is_similar_detection(det, prev_det):
                        stability_count += 1
                        break
            
            # Eğer stabilite yeterli ise ekle
            if stability_count >= 1:  # En az 1 kez daha görülmüş
                stable_list.append(det)
        
        self.stable_detections = stable_list
        return stable_list
    
    def _is_similar_detection(self, det1, det2, iou_threshold=0.3):
        """İki detection benzer mi?"""
        try:
            x1_1, y1_1, x2_1, y2_1 = det1['bbox']
            x1_2, y1_2, x2_2, y2_2 = det2['bbox']
            
            # Intersection over Union (IoU) hesapla
            # Intersection
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return False
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            
            # Union
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            
            if union == 0:
                return False
            
            iou = intersection / union
            return iou > iou_threshold
            
        except:
            return False
    
    def _clear_detection_buffer(self):
        """Detection buffer temizle"""
        self.last_detections.clear()
        self.stable_detections.clear()
        print("🗑️ Detection buffer temizlendi!")
    
    def _setup_automatic_roi(self, frame):
        """Otomatik ROI ayarlama"""
        h, w = frame.shape[:2]
        
        # Frame'in ortasında %60'lık alan
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        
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
        """Enhanced metal nesne tespiti"""
        if self.detector is None:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLOE prediction - Düşük confidence threshold
            results = self.detector.model.predict(pil_frame, conf=self.detection_threshold, verbose=False)
            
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
                
                # Minimum confidence filtresi
                if conf >= 0.1:  # 0.1'den yüksek confidence'lar
                    detection_list.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class': 'metal'
                    })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🔍 {len(detection_list)} metal nesne tespit edildi! (Threshold: {self.detection_threshold})")
                for i, det in enumerate(detection_list):
                    print(f"   Metal {i+1}: confidence={det['confidence']:.3f}")
            
            return detection_list
            
        except Exception as e:
            print(f"⚠️ Detection hatası: {e}")
            return []
    
    def _draw_detection_results(self, frame, detections):
        """Enhanced detection sonuçlarını çiz"""
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Confidence'a göre renk
            if conf > 0.3:
                color = (0, 255, 0)  # Yüksek confidence - yeşil
            elif conf > 0.15:
                color = (0, 255, 255)  # Orta confidence - sarı  
            else:
                color = (0, 165, 255)  # Düşük confidence - turuncu
            
            # Detection bbox - kalın çizgi
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            
            # Confidence text - büyük font
            text = f"Metal {conf:.3f}"
            cv2.putText(frame, text, (x1, y1-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Metal center point - büyük
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 8, (0, 255, 255), -1)
            cv2.circle(frame, (center_x, center_y), 10, color, 2)
            
            # Detection ID
            cv2.putText(frame, f"ID:{i+1}", (x1, y1-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 3D tracking (eğer mümkünse)
            try:
                # ROI keypoint detection
                roi_frame = frame[y1:y2, x1:x2]
                if roi_frame.size > 0:
                    # Enhanced keypoint detection
                    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
                    corners = cv2.goodFeaturesToTrack(gray, 30, 0.01, 8)
                    
                    if corners is not None:
                        for corner in corners:
                            px, py = corner.ravel()
                            global_x = int(px + x1)
                            global_y = int(py + y1)
                            cv2.circle(frame, (global_x, global_y), 3, (0, 255, 255), -1)
                        
                        # Enhanced keypoint sayısı göster
                        kp_text = f"KP: {len(corners)}"
                        cv2.putText(frame, kp_text, (x2-80, y1-15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
            
            except Exception as e:
                pass  # Keypoint detection hatası görmezden gel
        
        return frame
    
    def _draw_roi(self, frame):
        """Enhanced ROI çiz"""
        if self.roi_bbox:
            x1, y1, x2, y2 = self.roi_bbox
            # ROI border - kalın çizgi
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            # ROI bilgisi - büyük text
            cv2.putText(frame, f"ROI: {x2-x1}x{y2-y1}", 
                       (x1, y1-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    def _add_overlay_info(self, frame):
        """Enhanced overlay bilgileri ekle"""
        # Frame sayısı - büyük
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Detection sayısı - büyük
        cv2.putText(frame, f"Total Detections: {self.detection_count}", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Stable detections sayısı
        stable_count = len(self.stable_detections)
        cv2.putText(frame, f"Stable: {stable_count}", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Detection threshold
        cv2.putText(frame, f"Threshold: {self.detection_threshold}", 
                   (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Timestamp - büyük
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (frame.shape[1]-150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # IP Camera Live - büyük
        cv2.putText(frame, "IP CAMERA LIVE", 
                   (frame.shape[1]-200, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Enhanced mode
        cv2.putText(frame, "ENHANCED MODE", 
                   (frame.shape[1]-200, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # RTSP URL (kısaltılmış)
        url_text = "192.168.150.59"
        cv2.putText(frame, url_text, 
                   (10, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def _save_frame(self, frame):
        """Frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/enhanced_rtsp_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Enhanced frame kaydedildi: {filename}")
    
    def _print_analysis(self):
        """Enhanced anlık analiz raporu"""
        print("\n📊 ENHANCED ANALİZ RAPORU")
        print("=" * 50)
        print(f"🔗 IP Kamera: {self.rtsp_url}")
        print(f"📹 Toplam frame: {self.frame_count}")
        print(f"🔍 Toplam detection: {self.detection_count}")
        print(f"📊 Stable detections: {len(self.stable_detections)}")
        print(f"🎯 Detection threshold: {self.detection_threshold}")
        print(f"📊 Buffer size: {len(self.last_detections)}")
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Detection oranı: {detection_rate:.1f}%")
        print(f"🎯 ROI: {self.roi_bbox}")
        print("=" * 50)
    
    def _print_final_analysis(self):
        """Enhanced final analiz raporu"""
        print("\n📊 ENHANCED FINAL ANALİZ RAPORU")
        print("=" * 60)
        print(f"🔗 IP Kamera URL: {self.rtsp_url}")
        print(f"📹 Toplam işlenen frame: {self.frame_count}")
        print(f"🔍 Toplam metal tespiti: {self.detection_count}")
        print(f"📊 Final stable detections: {len(self.stable_detections)}")
        print(f"🎯 Used detection threshold: {self.detection_threshold}")
        
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Enhanced detection başarı oranı: {detection_rate:.1f}%")
        
        print(f"🎯 Final ROI: {self.roi_bbox}")
        print("✅ Enhanced RTSP Metal Detection tamamlandı!")
        print("=" * 60)


def main():
    """Ana fonksiyon - Enhanced RTSP detection"""
    print("📡 Enhanced RTSP IP Camera Metal Detection")
    print("=" * 60)
    print("🎯 IP Kamera: 192.168.150.59")
    print("👤 Kullanıcı: admin")
    print("🔑 Şifre: HeysemAI246")
    print("🚀 Enhanced detection with stability control")
    print("=" * 60)
    
    # RTSP URL
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Enhanced detector oluştur ve başlat
    detector = RTSPMetalDetector(rtsp_url)
    detector.start_detection()


if __name__ == "__main__":
    main()
