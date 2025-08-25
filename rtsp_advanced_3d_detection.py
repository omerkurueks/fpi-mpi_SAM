"""
RTSP IP Camera Advanced 3D Metal Detection with Rotation & Hand Tracking
Gelişmiş rotasyon tespiti ve el takibi ile metal detection
"""

import cv2
import numpy as np
import sys
import os
import time
import math
from datetime import datetime

# Add src directory to path
sys.path.append('src')

class Advanced3DMetalDetector:
    """Gelişmiş 3D Metal Detection with Rotation & Hand Tracking"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """Advanced detector başlatıcı"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        self.roi_bbox = None
        
        # Advanced detection features
        self.adaptive_roi = True  # Dinamik ROI
        self.rotation_detection = True  # Rotasyon tespiti
        self.hand_tracking = True  # El takibi
        self.full_frame_scan = True  # Tüm frame tarama
        
        # Detection stability
        self.last_detections = []
        self.detection_buffer_size = 5  # Daha büyük buffer
        self.stable_detections = []
        self.detection_threshold = 0.03  # Daha hassas threshold
        
        # Rotation tracking
        self.previous_contours = []
        self.rotation_angles = []
        
        # Adaptive ROI tracking
        self.roi_history = []
        self.roi_expand_factor = 1.5  # ROI genişletme faktörü
        
        print("🚀 Advanced 3D Metal Detector with Rotation başlatılıyor...")
        print(f"🔗 IP Kamera: {rtsp_url}")
        print("🔄 Rotasyon detection: AKTIF")
        print("👋 El takibi: AKTIF") 
        print("🎯 Adaptive ROI: AKTIF")
        print("🔍 Full frame scanning: AKTIF")
        
        # Enhanced detector import
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ Advanced metal detection sistem hazır!")
        except Exception as e:
            print(f"❌ Detection sistem hatası: {e}")
            return
    
    def start_detection(self):
        """Advanced detection başlat"""
        print("\n📡 IP kamera bağlantısı kuruluyor...")
        
        # RTSP bağlantısı
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print("❌ IP kamera bağlantısı BAŞARISIZ!")
            return
        
        print("✅ IP kamera bağlantısı BAŞARILI!")
        
        # İlk frame ile setup
        ret, first_frame = cap.read()
        if ret:
            self._setup_full_frame_roi(first_frame)
            print(f"🎯 Full frame ROI ayarlandı: {self.roi_bbox}")
        
        print("\n📋 Advanced Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'f' - Full frame scan toggle")
        print("   'r' - Rotation detection toggle")
        print("   'h' - Hand tracking toggle")
        print("   'a' - Adaptive ROI toggle")
        print("   'd' - Manual detection")
        print("   'i' - Detaylı analiz")
        
        # Detection loop
        last_detection_time = time.time()
        detection_interval = 0.2  # Çok sık detection
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı...")
                    time.sleep(1)
                    continue
                
                self.frame_count += 1
                current_time = time.time()
                
                # Sürekli advanced detection
                if current_time - last_detection_time > detection_interval:
                    # Full frame detection (ROI sınırlaması yok)
                    raw_detections = self._detect_metals_full_frame(frame)
                    
                    # Rotation analysis
                    if self.rotation_detection and raw_detections:
                        raw_detections = self._analyze_rotation(frame, raw_detections)
                    
                    # Hand tracking analysis
                    if self.hand_tracking:
                        hand_regions = self._detect_hand_regions(frame)
                        raw_detections = self._check_metal_in_hands(raw_detections, hand_regions)
                    
                    # Stability check
                    stable_detections = self._get_advanced_stable_detections(raw_detections)
                    
                    # Adaptive ROI update
                    if self.adaptive_roi and stable_detections:
                        self._update_adaptive_roi(stable_detections, frame.shape)
                    
                    # Frame güncelle
                    frame = self._draw_advanced_results(frame, stable_detections)
                    last_detection_time = current_time
                
                # Her frame'de stable detections göster
                else:
                    if self.stable_detections:
                        frame = self._draw_advanced_results(frame, self.stable_detections)
                
                # Advanced overlays
                self._add_advanced_overlay(frame)
                
                # Display
                cv2.imshow('Advanced 3D Metal Detection with Rotation', frame)
                
                # Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_advanced_frame(frame)
                elif key == ord('f'):
                    self.full_frame_scan = not self.full_frame_scan
                    print(f"🔍 Full frame scan: {'AKTIF' if self.full_frame_scan else 'KAPALI'}")
                elif key == ord('r'):
                    self.rotation_detection = not self.rotation_detection
                    print(f"🔄 Rotation detection: {'AKTIF' if self.rotation_detection else 'KAPALI'}")
                elif key == ord('h'):
                    self.hand_tracking = not self.hand_tracking
                    print(f"👋 Hand tracking: {'AKTIF' if self.hand_tracking else 'KAPALI'}")
                elif key == ord('a'):
                    self.adaptive_roi = not self.adaptive_roi
                    print(f"🎯 Adaptive ROI: {'AKTIF' if self.adaptive_roi else 'KAPALI'}")
                elif key == ord('d'):
                    print("🔍 Manuel advanced detection...")
                    detection_results = self._detect_metals_full_frame(frame)
                    self.stable_detections = detection_results
                elif key == ord('i'):
                    self._print_detailed_analysis()
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Advanced 3D detection tamamlandı!")
            self._print_final_advanced_analysis()
    
    def _setup_full_frame_roi(self, frame):
        """Tüm frame'i ROI olarak ayarla"""
        h, w = frame.shape[:2]
        # Tüm frame'i kapsayan ROI - sınır yok
        self.roi_bbox = [0, 0, w, h]
    
    def _detect_metals_full_frame(self, frame):
        """Tüm frame'de metal detection (ROI sınırlaması yok)"""
        if self.detector is None:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLOE prediction - Çok hassas threshold
            results = self.detector.model.predict(pil_frame, conf=self.detection_threshold, verbose=False)
            
            if len(results) == 0:
                return []
            
            # Supervision formatına çevir
            detections = sv.Detections.from_ultralytics(results[0])
            
            if len(detections) == 0:
                return []
            
            # ROI filtresi KALDIRILDI - tüm frame'de ara
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                # Minimum confidence filtresi
                if conf >= 0.05:  # Düşük threshold
                    detection_list.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class': 'metal',
                        'rotation_angle': 0,  # Başlangıç rotasyonu
                        'in_hand': False,  # El içinde mi?
                        'area': (x2-x1) * (y2-y1)
                    })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🔍 {len(detection_list)} metal tespit edildi! (Full Frame, Threshold: {self.detection_threshold})")
                for i, det in enumerate(detection_list):
                    print(f"   Metal {i+1}: conf={det['confidence']:.3f}, area={det['area']}")
            
            return detection_list
            
        except Exception as e:
            print(f"⚠️ Detection hatası: {e}")
            return []
    
    def _analyze_rotation(self, frame, detections):
        """Rotasyon analizi yap"""
        for det in detections:
            try:
                x1, y1, x2, y2 = det['bbox']
                
                # Metal bölgesini al
                metal_roi = frame[y1:y2, x1:x2]
                if metal_roi.size == 0:
                    continue
                
                # Gri tonlama
                gray = cv2.cvtColor(metal_roi, cv2.COLOR_BGR2GRAY)
                
                # Contour detection
                edges = cv2.Canny(gray, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # En büyük contour
                    largest_contour = max(contours, key=cv2.contourArea)
                    
                    # Minimum area rectangle - rotasyon açısı
                    if len(largest_contour) >= 5:
                        rect = cv2.minAreaRect(largest_contour)
                        angle = rect[2]
                        
                        # Açıyı normalize et (-90 ile 90 arası)
                        if angle < -45:
                            angle += 90
                        
                        det['rotation_angle'] = angle
                        
                        # Rotasyon history'e ekle
                        self.rotation_angles.append(angle)
                        if len(self.rotation_angles) > 10:
                            self.rotation_angles.pop(0)
                    
                    # Contour points global koordinatlara çevir
                    global_contour = largest_contour + [x1, y1]
                    det['contour'] = global_contour
                
            except Exception as e:
                print(f"⚠️ Rotasyon analiz hatası: {e}")
                det['rotation_angle'] = 0
        
        return detections
    
    def _detect_hand_regions(self, frame):
        """El bölgelerini tespit et (basit skin color detection)"""
        try:
            # HSV formatına çevir
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Skin color range (el rengi)
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            
            # Skin mask
            skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
            
            # Morfolojik işlemler
            kernel = np.ones((3,3), np.uint8)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
            
            # Contours bul
            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            hand_regions = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Minimum el alanı
                    x, y, w, h = cv2.boundingRect(contour)
                    hand_regions.append([x, y, x+w, y+h])
            
            return hand_regions
            
        except Exception as e:
            print(f"⚠️ El tespit hatası: {e}")
            return []
    
    def _check_metal_in_hands(self, detections, hand_regions):
        """Metal nesnelerin el içinde olup olmadığını kontrol et"""
        for det in detections:
            det['in_hand'] = False
            
            metal_x1, metal_y1, metal_x2, metal_y2 = det['bbox']
            metal_center_x = (metal_x1 + metal_x2) // 2
            metal_center_y = (metal_y1 + metal_y2) // 2
            
            for hand_region in hand_regions:
                hand_x1, hand_y1, hand_x2, hand_y2 = hand_region
                
                # Metal merkezi el içinde mi?
                if (hand_x1 < metal_center_x < hand_x2 and 
                    hand_y1 < metal_center_y < hand_y2):
                    det['in_hand'] = True
                    print(f"👋 Metal nesne el içinde tespit edildi!")
                    break
        
        return detections
    
    def _update_adaptive_roi(self, detections, frame_shape):
        """Adaptive ROI güncelle"""
        if not detections:
            return
        
        # Tüm detection bbox'larını kapsayan alan bul
        all_x1 = min([det['bbox'][0] for det in detections])
        all_y1 = min([det['bbox'][1] for det in detections])
        all_x2 = max([det['bbox'][2] for det in detections])
        all_y2 = max([det['bbox'][3] for det in detections])
        
        # ROI'yi genişlet
        h, w = frame_shape[:2]
        
        expand_w = int((all_x2 - all_x1) * (self.roi_expand_factor - 1) / 2)
        expand_h = int((all_y2 - all_y1) * (self.roi_expand_factor - 1) / 2)
        
        new_x1 = max(0, all_x1 - expand_w)
        new_y1 = max(0, all_y1 - expand_h)
        new_x2 = min(w, all_x2 + expand_w)
        new_y2 = min(h, all_y2 + expand_h)
        
        # ROI history'e ekle
        self.roi_history.append([new_x1, new_y1, new_x2, new_y2])
        if len(self.roi_history) > 5:
            self.roi_history.pop(0)
        
        # Ortalama ROI hesapla
        if len(self.roi_history) >= 3:
            avg_x1 = int(np.mean([roi[0] for roi in self.roi_history]))
            avg_y1 = int(np.mean([roi[1] for roi in self.roi_history]))
            avg_x2 = int(np.mean([roi[2] for roi in self.roi_history]))
            avg_y2 = int(np.mean([roi[3] for roi in self.roi_history]))
            
            self.roi_bbox = [avg_x1, avg_y1, avg_x2, avg_y2]
    
    def _get_advanced_stable_detections(self, new_detections):
        """Gelişmiş stability kontrolü"""
        # Detection buffer'a ekle
        self.last_detections.append(new_detections)
        
        if len(self.last_detections) > self.detection_buffer_size:
            self.last_detections.pop(0)
        
        if len(self.last_detections) < 2:
            self.stable_detections = new_detections
            return new_detections
        
        # Advanced stability analysis
        stable_list = []
        
        for det in new_detections:
            stability_score = 0
            rotation_stability = 0
            
            # Önceki detectionlarla karşılaştır
            for prev_detections in self.last_detections[:-1]:
                for prev_det in prev_detections:
                    if self._is_similar_advanced_detection(det, prev_det):
                        stability_score += 1
                        
                        # Rotasyon stabilitesi
                        if abs(det.get('rotation_angle', 0) - prev_det.get('rotation_angle', 0)) < 15:
                            rotation_stability += 1
                        break
            
            # Stabilite threshold
            min_stability = max(1, len(self.last_detections) // 2)
            
            if stability_score >= min_stability:
                # Rotasyon bilgisini ekle
                if rotation_stability > 0:
                    det['rotation_stable'] = True
                stable_list.append(det)
        
        self.stable_detections = stable_list
        return stable_list
    
    def _is_similar_advanced_detection(self, det1, det2, iou_threshold=0.3):
        """Gelişmiş detection benzerlik kontrolü"""
        try:
            x1_1, y1_1, x2_1, y2_1 = det1['bbox']
            x1_2, y1_2, x2_2, y2_2 = det2['bbox']
            
            # IoU hesapla
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return False
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            
            if union == 0:
                return False
            
            iou = intersection / union
            
            # Ek similarity checks
            area_ratio = min(area1, area2) / max(area1, area2)
            
            return iou > iou_threshold and area_ratio > 0.5
            
        except:
            return False
    
    def _draw_advanced_results(self, frame, detections):
        """Gelişmiş detection sonuçlarını çiz"""
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            rotation = det.get('rotation_angle', 0)
            in_hand = det.get('in_hand', False)
            
            # Renk belirleme
            if in_hand:
                color = (255, 0, 255)  # Magenta - el içinde
            elif conf > 0.3:
                color = (0, 255, 0)    # Yeşil - yüksek confidence
            elif conf > 0.15:
                color = (0, 255, 255)  # Sarı - orta confidence
            else:
                color = (0, 165, 255)  # Turuncu - düşük confidence
            
            # Detection bbox - kalın çizgi
            thickness = 6 if in_hand else 4
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Advanced text info
            info_text = f"Metal-{i+1}"
            conf_text = f"C:{conf:.3f}"
            rot_text = f"R:{rotation:.1f}°"
            
            cv2.putText(frame, info_text, (x1, y1-45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, conf_text, (x1, y1-25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, rot_text, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # El içinde işareti
            if in_hand:
                cv2.putText(frame, "IN HAND!", (x1, y2+25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            # Metal center + rotation arrow
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 8, color, -1)
            
            # Rotation arrow
            if abs(rotation) > 5:  # Sadece belirgin rotasyonları göster
                arrow_length = 30
                angle_rad = math.radians(rotation)
                end_x = int(center_x + arrow_length * math.cos(angle_rad))
                end_y = int(center_y + arrow_length * math.sin(angle_rad))
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y), 
                               (255, 255, 0), 3, tipLength=0.3)
            
            # Contour çiz (eğer varsa)
            if 'contour' in det:
                cv2.drawContours(frame, [det['contour']], -1, (0, 255, 255), 2)
        
        return frame
    
    def _add_advanced_overlay(self, frame):
        """Gelişmiş overlay bilgileri"""
        h, w = frame.shape[:2]
        
        # Ana bilgiler
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Detections: {self.detection_count}", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Stable: {len(self.stable_detections)}", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Advanced features status
        y_offset = 160
        features = [
            ("Full Frame", self.full_frame_scan),
            ("Rotation", self.rotation_detection),
            ("Hand Track", self.hand_tracking),
            ("Adaptive ROI", self.adaptive_roi)
        ]
        
        for feature, status in features:
            status_color = (0, 255, 0) if status else (0, 0, 255)
            status_text = "ON" if status else "OFF"
            cv2.putText(frame, f"{feature}: {status_text}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            y_offset += 30
        
        # Threshold info
        cv2.putText(frame, f"Threshold: {self.detection_threshold}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Rotation info
        if self.rotation_angles:
            avg_rotation = np.mean(self.rotation_angles[-5:])  # Son 5 açının ortalaması
            cv2.putText(frame, f"Avg Rotation: {avg_rotation:.1f}°", 
                       (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (w-150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Advanced mode
        cv2.putText(frame, "ADVANCED 3D MODE", 
                   (w-250, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # ROI info (eğer adaptive ise)
        if self.adaptive_roi and self.roi_bbox:
            roi_w = self.roi_bbox[2] - self.roi_bbox[0]
            roi_h = self.roi_bbox[3] - self.roi_bbox[1]
            cv2.putText(frame, f"ROI: {roi_w}x{roi_h}", 
                       (w-200, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    def _save_advanced_frame(self, frame):
        """Advanced frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/advanced_3d_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Advanced 3D frame kaydedildi: {filename}")
    
    def _print_detailed_analysis(self):
        """Detaylı analiz raporu"""
        print("\n📊 ADVANCED 3D ANALİZ RAPORU")
        print("=" * 60)
        print(f"🔗 IP Kamera: {self.rtsp_url}")
        print(f"📹 Toplam frame: {self.frame_count}")
        print(f"🔍 Toplam detection: {self.detection_count}")
        print(f"📊 Stable detections: {len(self.stable_detections)}")
        print(f"🎯 Detection threshold: {self.detection_threshold}")
        
        # Feature status
        print(f"🔍 Full frame scan: {'AKTIF' if self.full_frame_scan else 'KAPALI'}")
        print(f"🔄 Rotation detection: {'AKTIF' if self.rotation_detection else 'KAPALI'}")
        print(f"👋 Hand tracking: {'AKTIF' if self.hand_tracking else 'KAPALI'}")
        print(f"🎯 Adaptive ROI: {'AKTIF' if self.adaptive_roi else 'KAPALI'}")
        
        # Rotation analysis
        if self.rotation_angles:
            avg_rot = np.mean(self.rotation_angles)
            std_rot = np.std(self.rotation_angles)
            print(f"🔄 Ortalama rotasyon: {avg_rot:.1f}° (±{std_rot:.1f}°)")
        
        # Detection rate
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Detection oranı: {detection_rate:.1f}%")
        
        print("=" * 60)
    
    def _print_final_advanced_analysis(self):
        """Final advanced analiz"""
        print("\n📊 ADVANCED 3D FINAL RAPOR")
        print("=" * 70)
        print(f"🔗 IP Kamera URL: {self.rtsp_url}")
        print(f"📹 Toplam işlenen frame: {self.frame_count}")
        print(f"🔍 Toplam metal tespiti: {self.detection_count}")
        print(f"📊 Final stable detections: {len(self.stable_detections)}")
        print(f"🎯 Detection threshold: {self.detection_threshold}")
        
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Advanced detection başarı oranı: {detection_rate:.1f}%")
        
        # Advanced features summary
        print(f"🔍 Full frame scanning: {'KULLANILDI' if self.full_frame_scan else 'KULLANILMADI'}")
        print(f"🔄 Rotation detection: {'KULLANILDI' if self.rotation_detection else 'KULLANILMADI'}")
        print(f"👋 Hand tracking: {'KULLANILDI' if self.hand_tracking else 'KULLANILMADI'}")
        print(f"🎯 Adaptive ROI: {'KULLANILDI' if self.adaptive_roi else 'KULLANILMADI'}")
        
        if self.rotation_angles:
            print(f"🔄 Toplam {len(self.rotation_angles)} rotasyon ölçümü yapıldı")
            avg_rotation = np.mean(self.rotation_angles)
            print(f"🔄 Ortalama nesne rotasyonu: {avg_rotation:.1f}°")
        
        print("✅ Advanced 3D Metal Detection with Rotation tamamlandı!")
        print("=" * 70)


def main():
    """Ana fonksiyon - Advanced 3D detection"""
    print("📡 Advanced 3D Metal Detection with Rotation & Hand Tracking")
    print("=" * 70)
    print("🎯 IP Kamera: 192.168.150.59")
    print("👤 Kullanıcı: admin")
    print("🔑 Şifre: HeysemAI246")
    print("🚀 Advanced features:")
    print("   • Full frame scanning (ROI sınırlaması yok)")
    print("   • Rotation detection (nesne rotasyonu)")
    print("   • Hand tracking (el takibi)")
    print("   • Adaptive ROI (dinamik takip alanı)")
    print("=" * 70)
    
    # RTSP URL
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Advanced detector oluştur ve başlat
    detector = Advanced3DMetalDetector(rtsp_url)
    detector.start_detection()


if __name__ == "__main__":
    main()
