"""
RTSP IP Camera Advanced 3D Pen Detection with Rotation & Hand Tracking
Gelişmiş kalem tespiti - rotasyon ve el takibi ile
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

class Advanced3DPenDetector:
    """Gelişmiş 3D Pen Detection with Rotation & Hand Tracking"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """Advanced pen detector başlatıcı"""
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
        self.detection_threshold = 0.03  # Hassas threshold
        
        # Pen-specific detection
        self.pen_classes = ['pen', 'pencil', 'marker', 'highlighter']  # Kalem sınıfları
        self.pen_color_ranges = {
            'blue': ([100, 50, 50], [130, 255, 255]),
            'red': ([0, 50, 50], [10, 255, 255]),
            'black': ([0, 0, 0], [180, 255, 30]),
            'green': ([40, 50, 50], [80, 255, 255])
        }
        
        # Rotation tracking
        self.previous_contours = []
        self.rotation_angles = []
        
        # Adaptive ROI tracking
        self.roi_history = []
        self.roi_expand_factor = 1.5
        
        print("🖊️ Advanced 3D Pen Detector with Rotation başlatılıyor...")
        print(f"🔗 IP Kamera: {rtsp_url}")
        print("🔄 Kalem rotasyon detection: AKTIF")
        print("👋 El takibi: AKTIF") 
        print("🎯 Adaptive ROI: AKTIF")
        print("🔍 Full frame scanning: AKTIF")
        print("✏️ Kalem sınıfları: pen, pencil, marker, highlighter")
        
        # Enhanced detector import
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ Advanced pen detection sistem hazır!")
        except Exception as e:
            print(f"❌ Detection sistem hatası: {e}")
            return
    
    def start_detection(self):
        """Advanced pen detection başlat"""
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
        
        print("\n📋 Advanced Pen Detection Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'f' - Full frame scan toggle")
        print("   'r' - Rotation detection toggle")
        print("   'h' - Hand tracking toggle")
        print("   'a' - Adaptive ROI toggle")
        print("   'p' - Pen color analysis")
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
                
                # Sürekli advanced pen detection
                if current_time - last_detection_time > detection_interval:
                    # Full frame pen detection
                    raw_detections = self._detect_pens_full_frame(frame)
                    
                    # Pen color analysis
                    if raw_detections:
                        raw_detections = self._analyze_pen_colors(frame, raw_detections)
                    
                    # Rotation analysis
                    if self.rotation_detection and raw_detections:
                        raw_detections = self._analyze_pen_rotation(frame, raw_detections)
                    
                    # Hand tracking analysis
                    if self.hand_tracking:
                        hand_regions = self._detect_hand_regions(frame)
                        raw_detections = self._check_pen_in_hands(raw_detections, hand_regions)
                    
                    # Stability check
                    stable_detections = self._get_advanced_stable_detections(raw_detections)
                    
                    # Adaptive ROI update
                    if self.adaptive_roi and stable_detections:
                        self._update_adaptive_roi(stable_detections, frame.shape)
                    
                    # Frame güncelle
                    frame = self._draw_advanced_pen_results(frame, stable_detections)
                    last_detection_time = current_time
                
                # Her frame'de stable detections göster
                else:
                    if self.stable_detections:
                        frame = self._draw_advanced_pen_results(frame, self.stable_detections)
                
                # Advanced overlays
                self._add_advanced_pen_overlay(frame)
                
                # Display
                cv2.imshow('Advanced 3D Pen Detection with Rotation', frame)
                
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
                elif key == ord('p'):
                    self._analyze_frame_colors(frame)
                elif key == ord('d'):
                    print("🔍 Manuel advanced pen detection...")
                    detection_results = self._detect_pens_full_frame(frame)
                    self.stable_detections = detection_results
                elif key == ord('i'):
                    self._print_detailed_pen_analysis()
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Advanced 3D pen detection tamamlandı!")
            self._print_final_pen_analysis()
    
    def _setup_full_frame_roi(self, frame):
        """Tüm frame'i ROI olarak ayarla"""
        h, w = frame.shape[:2]
        # Tüm frame'i kapsayan ROI - sınır yok
        self.roi_bbox = [0, 0, w, h]
    
    def _detect_pens_full_frame(self, frame):
        """Tüm frame'de kalem detection"""
        if self.detector is None:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLOE prediction - Kalem tespiti için hassas threshold
            results = self.detector.model.predict(pil_frame, conf=self.detection_threshold, verbose=False)
            
            if len(results) == 0:
                return []
            
            # Supervision formatına çevir
            detections = sv.Detections.from_ultralytics(results[0])
            
            if len(detections) == 0:
                return []
            
            # Detection listesi oluştur - kalem benzeri uzun nesneleri filtrele
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                # Bbox boyut kontrolü - kalem benzeri uzun nesneler
                width = x2 - x1
                height = y2 - y1
                aspect_ratio = max(width, height) / min(width, height)
                area = width * height
                
                # Kalem kriterleri: uzun nesne (aspect ratio > 2) ve uygun boyut
                if (conf >= 0.05 and 
                    aspect_ratio > 2.0 and  # Uzun nesne
                    area > 500 and area < 50000):  # Uygun boyut aralığı
                    
                    detection_list.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class': 'pen',  # Genel kalem sınıfı
                        'rotation_angle': 0,
                        'in_hand': False,
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'width': width,
                        'height': height,
                        'pen_color': 'unknown',
                        'pen_length': max(width, height)
                    })
            
            self.detection_count += len(detection_list)
            
            if detection_list:
                print(f"🖊️ {len(detection_list)} kalem tespit edildi! (Full Frame, Threshold: {self.detection_threshold})")
                for i, det in enumerate(detection_list):
                    print(f"   Kalem {i+1}: conf={det['confidence']:.3f}, " + 
                          f"uzunluk={det['pen_length']}, ratio={det['aspect_ratio']:.1f}")
            
            return detection_list
            
        except Exception as e:
            print(f"⚠️ Pen detection hatası: {e}")
            return []
    
    def _analyze_pen_colors(self, frame, detections):
        """Kalem renklerini analiz et"""
        for det in detections:
            try:
                x1, y1, x2, y2 = det['bbox']
                
                # Kalem bölgesini al
                pen_roi = frame[y1:y2, x1:x2]
                if pen_roi.size == 0:
                    continue
                
                # HSV formatına çevir
                hsv_roi = cv2.cvtColor(pen_roi, cv2.COLOR_BGR2HSV)
                
                # Her renk için kontrol
                max_pixel_count = 0
                detected_color = 'unknown'
                
                for color_name, (lower, upper) in self.pen_color_ranges.items():
                    lower = np.array(lower)
                    upper = np.array(upper)
                    
                    # Renk maskesi
                    mask = cv2.inRange(hsv_roi, lower, upper)
                    pixel_count = cv2.countNonZero(mask)
                    
                    if pixel_count > max_pixel_count:
                        max_pixel_count = pixel_count
                        detected_color = color_name
                
                # Minimum pixel sayısı kontrolü
                total_pixels = pen_roi.shape[0] * pen_roi.shape[1]
                if max_pixel_count > total_pixels * 0.05:  # %5'den fazla
                    det['pen_color'] = detected_color
                else:
                    det['pen_color'] = 'unknown'
                    
            except Exception as e:
                print(f"⚠️ Renk analiz hatası: {e}")
                det['pen_color'] = 'unknown'
        
        return detections
    
    def _analyze_pen_rotation(self, frame, detections):
        """Kalem rotasyon analizi"""
        for det in detections:
            try:
                x1, y1, x2, y2 = det['bbox']
                
                # Kalem bölgesini al
                pen_roi = frame[y1:y2, x1:x2]
                if pen_roi.size == 0:
                    continue
                
                # Gri tonlama
                gray = cv2.cvtColor(pen_roi, cv2.COLOR_BGR2GRAY)
                
                # Kalem edge detection
                edges = cv2.Canny(gray, 30, 100)
                
                # Hough Line Transform - kalem çizgilerini bul
                lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=20)
                
                if lines is not None and len(lines) > 0:
                    # En belirgin çizgiyi al
                    rho, theta = lines[0][0]
                    
                    # Açıyı dereceye çevir
                    angle_degrees = np.degrees(theta) - 90
                    
                    # Açıyı normalize et (-90 ile 90 arası)
                    if angle_degrees > 90:
                        angle_degrees -= 180
                    elif angle_degrees < -90:
                        angle_degrees += 180
                    
                    det['rotation_angle'] = angle_degrees
                    
                    # Rotasyon history'e ekle
                    self.rotation_angles.append(angle_degrees)
                    if len(self.rotation_angles) > 10:
                        self.rotation_angles.pop(0)
                
                # Alternatif: Contour tabanlı rotasyon
                else:
                    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest_contour = max(contours, key=cv2.contourArea)
                        if len(largest_contour) >= 5:
                            rect = cv2.minAreaRect(largest_contour)
                            angle = rect[2]
                            
                            # Kalem yönü için açı düzeltmesi
                            if angle < -45:
                                angle += 90
                            
                            det['rotation_angle'] = angle
                            
                            # Global koordinatlara çevir
                            global_contour = largest_contour + [x1, y1]
                            det['contour'] = global_contour
                
            except Exception as e:
                print(f"⚠️ Kalem rotasyon analiz hatası: {e}")
                det['rotation_angle'] = 0
        
        return detections
    
    def _detect_hand_regions(self, frame):
        """El bölgelerini tespit et"""
        try:
            # HSV formatına çevir
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Skin color range (el rengi) - genişletilmiş aralık
            lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin1 = np.array([20, 255, 255], dtype=np.uint8)
            
            lower_skin2 = np.array([160, 20, 70], dtype=np.uint8)
            upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
            
            # İki skin mask birleştir
            skin_mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
            skin_mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(skin_mask1, skin_mask2)
            
            # Morfolojik işlemler
            kernel = np.ones((3,3), np.uint8)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
            
            # Contours bul
            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            hand_regions = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1500:  # El için minimum alan
                    x, y, w, h = cv2.boundingRect(contour)
                    hand_regions.append([x, y, x+w, y+h])
            
            return hand_regions
            
        except Exception as e:
            print(f"⚠️ El tespit hatası: {e}")
            return []
    
    def _check_pen_in_hands(self, detections, hand_regions):
        """Kalemlerin el içinde olup olmadığını kontrol et"""
        for det in detections:
            det['in_hand'] = False
            
            pen_x1, pen_y1, pen_x2, pen_y2 = det['bbox']
            pen_center_x = (pen_x1 + pen_x2) // 2
            pen_center_y = (pen_y1 + pen_y2) // 2
            
            for hand_region in hand_regions:
                hand_x1, hand_y1, hand_x2, hand_y2 = hand_region
                
                # Kalem merkezi el içinde mi?
                if (hand_x1 < pen_center_x < hand_x2 and 
                    hand_y1 < pen_center_y < hand_y2):
                    det['in_hand'] = True
                    print(f"✏️ Kalem el içinde tespit edildi! Renk: {det['pen_color']}")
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
                    if self._is_similar_pen_detection(det, prev_det):
                        stability_score += 1
                        
                        # Rotasyon stabilitesi
                        if abs(det.get('rotation_angle', 0) - prev_det.get('rotation_angle', 0)) < 20:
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
    
    def _is_similar_pen_detection(self, det1, det2, iou_threshold=0.3):
        """Kalem detection benzerlik kontrolü"""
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
            
            # Ek similarity checks - kalem uzunluğu benzerliği
            length1 = det1.get('pen_length', 0)
            length2 = det2.get('pen_length', 0)
            length_ratio = min(length1, length2) / max(length1, length2) if max(length1, length2) > 0 else 0
            
            return iou > iou_threshold and length_ratio > 0.7
            
        except:
            return False
    
    def _draw_advanced_pen_results(self, frame, detections):
        """Gelişmiş kalem detection sonuçlarını çiz"""
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            rotation = det.get('rotation_angle', 0)
            in_hand = det.get('in_hand', False)
            pen_color = det.get('pen_color', 'unknown')
            pen_length = det.get('pen_length', 0)
            
            # Renk belirleme
            if in_hand:
                color = (255, 0, 255)  # Magenta - el içinde
            elif pen_color == 'blue':
                color = (255, 0, 0)    # Mavi kalem
            elif pen_color == 'red':
                color = (0, 0, 255)    # Kırmızı kalem
            elif pen_color == 'green':
                color = (0, 255, 0)    # Yeşil kalem
            elif pen_color == 'black':
                color = (0, 0, 0)      # Siyah kalem
            elif conf > 0.3:
                color = (0, 255, 255)  # Sarı - yüksek confidence
            else:
                color = (0, 165, 255)  # Turuncu - düşük confidence
            
            # Detection bbox - kalın çizgi
            thickness = 6 if in_hand else 4
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Advanced pen info
            pen_text = f"Pen-{i+1}"
            conf_text = f"C:{conf:.3f}"
            rot_text = f"R:{rotation:.1f}°"
            color_text = f"Color:{pen_color}"
            length_text = f"L:{pen_length}"
            
            cv2.putText(frame, pen_text, (x1, y1-70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, conf_text, (x1, y1-50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, rot_text, (x1, y1-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, color_text, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, length_text, (x1, y2+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # El içinde işareti
            if in_hand:
                cv2.putText(frame, "IN HAND!", (x1, y2+45), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            # Kalem center + rotation arrow
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 8, color, -1)
            
            # Rotation arrow - kalem yönü
            if abs(rotation) > 5:
                arrow_length = 40
                angle_rad = math.radians(rotation)
                end_x = int(center_x + arrow_length * math.cos(angle_rad))
                end_y = int(center_y + arrow_length * math.sin(angle_rad))
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y), 
                               (255, 255, 0), 3, tipLength=0.3)
            
            # Contour çiz (eğer varsa)
            if 'contour' in det:
                cv2.drawContours(frame, [det['contour']], -1, (0, 255, 255), 2)
        
        return frame
    
    def _add_advanced_pen_overlay(self, frame):
        """Gelişmiş kalem overlay bilgileri"""
        h, w = frame.shape[:2]
        
        # Ana bilgiler
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Pen Detections: {self.detection_count}", 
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
            avg_rotation = np.mean(self.rotation_angles[-5:])
            cv2.putText(frame, f"Avg Pen Angle: {avg_rotation:.1f}°", 
                       (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (w-150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Pen mode
        cv2.putText(frame, "PEN DETECTION MODE", 
                   (w-280, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Pen detection info
        cv2.putText(frame, "Looking for: Pens, Pencils", 
                   (w-280, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def _analyze_frame_colors(self, frame):
        """Frame'deki renkleri analiz et"""
        print("\n🎨 FRAME RENK ANALİZİ")
        print("=" * 40)
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        for color_name, (lower, upper) in self.pen_color_ranges.items():
            lower = np.array(lower)
            upper = np.array(upper)
            
            mask = cv2.inRange(hsv, lower, upper)
            pixel_count = cv2.countNonZero(mask)
            total_pixels = frame.shape[0] * frame.shape[1]
            percentage = (pixel_count / total_pixels) * 100
            
            print(f"{color_name.upper()}: {percentage:.2f}% ({pixel_count} pixels)")
        
        print("=" * 40)
    
    def _save_advanced_frame(self, frame):
        """Advanced pen frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/pen_detection_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"🖊️ Pen detection frame kaydedildi: {filename}")
    
    def _print_detailed_pen_analysis(self):
        """Detaylı kalem analiz raporu"""
        print("\n📊 ADVANCED PEN ANALİZ RAPORU")
        print("=" * 60)
        print(f"🔗 IP Kamera: {self.rtsp_url}")
        print(f"📹 Toplam frame: {self.frame_count}")
        print(f"🖊️ Toplam pen detection: {self.detection_count}")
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
            print(f"🔄 Ortalama kalem açısı: {avg_rot:.1f}° (±{std_rot:.1f}°)")
        
        # Detection rate
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Pen detection oranı: {detection_rate:.1f}%")
        
        print("=" * 60)
    
    def _print_final_pen_analysis(self):
        """Final kalem analiz"""
        print("\n📊 ADVANCED PEN DETECTION FINAL RAPOR")
        print("=" * 70)
        print(f"🔗 IP Kamera URL: {self.rtsp_url}")
        print(f"📹 Toplam işlenen frame: {self.frame_count}")
        print(f"🖊️ Toplam kalem tespiti: {self.detection_count}")
        print(f"📊 Final stable detections: {len(self.stable_detections)}")
        print(f"🎯 Detection threshold: {self.detection_threshold}")
        
        if self.frame_count > 0:
            detection_rate = (self.detection_count / self.frame_count) * 100
            print(f"📊 Pen detection başarı oranı: {detection_rate:.1f}%")
        
        # Advanced features summary
        print(f"🔍 Full frame scanning: {'KULLANILDI' if self.full_frame_scan else 'KULLANILMADI'}")
        print(f"🔄 Rotation detection: {'KULLANILDI' if self.rotation_detection else 'KULLANILMADI'}")
        print(f"👋 Hand tracking: {'KULLANILDI' if self.hand_tracking else 'KULLANILMADI'}")
        print(f"🎯 Adaptive ROI: {'KULLANILDI' if self.adaptive_roi else 'KULLANILMADI'}")
        
        if self.rotation_angles:
            print(f"🔄 Toplam {len(self.rotation_angles)} kalem rotasyon ölçümü yapıldı")
            avg_rotation = np.mean(self.rotation_angles)
            print(f"🔄 Ortalama kalem açısı: {avg_rotation:.1f}°")
        
        print("✅ Advanced Pen Detection with Rotation tamamlandı!")
        print("=" * 70)


def main():
    """Ana fonksiyon - Advanced Pen Detection"""
    print("🖊️ Advanced 3D Pen Detection with Rotation & Hand Tracking")
    print("=" * 70)
    print("🎯 IP Kamera: 192.168.150.59")
    print("👤 Kullanıcı: admin")
    print("🔑 Şifre: HeysemAI246")
    print("🚀 Kalem detection özellikleri:")
    print("   • Full frame scanning (ROI sınırlaması yok)")
    print("   • Pen rotation detection (kalem açısı)")
    print("   • Hand tracking (kalem el takibi)")
    print("   • Color analysis (kalem renk tespiti)")
    print("   • Adaptive ROI (dinamik takip alanı)")
    print("   • Pen shape filtering (uzun nesne filtresi)")
    print("=" * 70)
    
    # RTSP URL
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Advanced pen detector oluştur ve başlat
    detector = Advanced3DPenDetector(rtsp_url)
    detector.start_detection()


if __name__ == "__main__":
    main()
