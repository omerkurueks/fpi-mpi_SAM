"""
FPI ROI Metal Detection with 3D Keypoint Tracking
Bu modül, mevcut metal tespit sistemine 3D keypoint tracking özelliği ekler.
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import supervision as sv
from ultralytics import YOLOE
import torch
import cv2
from datetime import datetime
import json

# 3D tracking modülünü import et
from keypoint_3d_tracker import KeyPoint3DTracker, Object3DPose

# CUDA uygunluk kontrolü
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# HuggingFace'den ağırlık indir
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="jameslahm/yoloe", filename="yoloe-v8l-seg.pt", local_dir='.')

# --- SABİT ROI KOORDİNATLARI ---
FIXED_ROI = [235, 1010, 780, 1241]  # [x1, y1, x2, y2]

print(f"🎯 Sabit ROI koordinatları: {FIXED_ROI}")

# --- Metal tespit parametreleri ---
IMAGE_PATH = "data/fpi.jpeg"
NAMES = ["metal bar", "steel bar", "iron bar", "rectangular prism", "metal block", "steel beam", "iron beam", "metal piece", "industrial part", "steel product"]

class Enhanced3DMetalDetector:
    """3D keypoint tracking ile geliştirilmiş metal tespiti"""
    
    def __init__(self):
        print("🚀 Enhanced 3D Metal Detector başlatılıyor...")
        
        # Model yükle
        self.model = YOLOE("yoloe-v8l-seg.pt")
        if device == "cuda":
            self.model = self.model.cuda()
        self.model.set_classes(NAMES, self.model.get_text_pe(NAMES))
        
        # 3D Tracker başlat
        self.tracker_3d = KeyPoint3DTracker(output_dir="output/3d_tracking")
        
        print("✅ Sistem hazır!")
    
    def filter_detections_by_roi(self, detections, roi_bbox):
        """ROI içerisindeki tespitleri filtrele"""
        x1_roi, y1_roi, x2_roi, y2_roi = roi_bbox

        filtered_indices = []
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = bbox

            # Bbox'ın merkez noktası ROI içinde mi kontrol et
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            if x1_roi <= center_x <= x2_roi and y1_roi <= center_y <= y2_roi:
                filtered_indices.append(i)

        # Filtrelenmiş tespitleri döndür
        if filtered_indices:
            return detections[filtered_indices]
        else:
            return sv.Detections.empty()
    
    def draw_roi_on_image(self, image, roi_bbox, color=(255, 0, 0), thickness=4):
        """ROI alanını görüntü üzerinde çiz"""
        draw = ImageDraw.Draw(image)
        x1, y1, x2, y2 = roi_bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)

        # ROI bilgilerini yazdır
        roi_width = x2 - x1
        roi_height = y2 - y1
        text = f"ROI: {roi_width}x{roi_height}px"
        draw.text((x1, y1-25), text, fill=color)

        return image
    
    def detect_with_3d_tracking(self, image_path: str = None, roi_bbox: tuple = None):
        """3D tracking ile metal tespiti"""
        
        if image_path is None:
            image_path = IMAGE_PATH
        if roi_bbox is None:
            roi_bbox = FIXED_ROI
            
        print(f"\n🔍 3D Tracking ile metal tespiti başlatılıyor...")
        print(f"📁 Görüntü: {image_path}")
        print(f"📍 ROI: {roi_bbox}")
        
        # Görüntü yükle
        pil_image = Image.open(image_path)
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Metal tespiti yap
        print("🔎 Metal nesneleri tespit ediliyor...")
        results = self.model.predict(pil_image, conf=0.1, verbose=False)
        detections = sv.Detections.from_ultralytics(results[0])
        
        print(f"📊 Toplam tespit: {len(detections)}")
        
        # ROI filtresi
        roi_detections = self.filter_detections_by_roi(detections, roi_bbox)
        print(f"📍 ROI içerisindeki tespit: {len(roi_detections)}")
        
        if len(roi_detections) == 0:
            print("⚠️  ROI içerisinde metal tespit edilmedi!")
            return None, None, None
        
        # 3D Keypoint tracking işlemi
        print("🎯 3D keypoint tracking başlatılıyor...")
        object_poses = self.tracker_3d.process_detections(cv_image, roi_detections, roi_bbox)
        
        print(f"🎪 3D Pose tahminleri: {len(object_poses)}")
        
        # Görselleştirme
        print("🎨 Sonuçlar görselleştiriliyor...")
        annotated_image = self.create_enhanced_visualization(
            pil_image, detections, roi_detections, roi_bbox, object_poses
        )
        
        # Sonuçları kaydet
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Ana görselleştirme
        output_filename = f"enhanced_3d_detection_{timestamp}.jpg"
        output_path = os.path.join("output", output_filename)
        
        if not os.path.exists("output"):
            os.makedirs("output")
        
        annotated_image.save(output_path)
        
        # 3D tracking sonuçları
        viz_path, report_path = self.tracker_3d.save_results(
            cv_image, object_poses, roi_bbox, f"metal_3d_tracking_{timestamp}"
        )
        
        # Detaylı rapor oluştur
        detailed_report = self.generate_detailed_report(
            object_poses, roi_bbox, len(detections), len(roi_detections), 
            output_path, viz_path, report_path
        )
        
        return object_poses, output_path, detailed_report
    
    def create_enhanced_visualization(self, pil_image, all_detections, roi_detections, roi_bbox, object_poses):
        """Gelişmiş görselleştirme"""
        annotated_image = pil_image.copy()
        
        # ROI alanını çiz (kırmızı)
        annotated_image = self.draw_roi_on_image(annotated_image, roi_bbox, color=(255, 0, 0), thickness=4)
        
        # Tüm tespitleri gri renkte çiz
        if len(all_detections) > 0:
            annotated_image = sv.BoxAnnotator(color=sv.Color.from_hex("#808080")).annotate(
                scene=annotated_image, detections=all_detections)
        
        # ROI içerisindeki tespitleri yeşil renkte çiz
        if len(roi_detections) > 0:
            annotated_image = sv.BoxAnnotator(color=sv.Color.from_hex("#00FF00"), thickness=4).annotate(
                scene=annotated_image, detections=roi_detections)
            annotated_image = sv.LabelAnnotator(color=sv.Color.from_hex("#00FF00")).annotate(
                scene=annotated_image, detections=roi_detections)
        
        # 3D keypoint'leri çiz
        draw = ImageDraw.Draw(annotated_image)
        
        for i, pose in enumerate(object_poses):
            # Keypoint'leri çiz
            for kp in pose.keypoints:
                # Keypoint size confidence'a göre ayarla
                size = max(2, int(kp.confidence * 8))
                draw.ellipse(
                    [kp.x - size, kp.y - size, kp.x + size, kp.y + size],
                    fill=(255, 255, 0), outline=(255, 165, 0), width=2
                )
            
            # 3D pose bilgilerini bbox üzerine yaz
            x1, y1, x2, y2 = pose.bbox
            pose_info = f"ID:{pose.object_id} | Pos:({pose.position[0]:.0f},{pose.position[1]:.0f},{pose.position[2]:.0f})"
            rotation_info = f"Rot:({np.degrees(pose.rotation[0]):.1f}°,{np.degrees(pose.rotation[1]):.1f}°,{np.degrees(pose.rotation[2]):.1f}°)"
            
            draw.text((x1, y1-50), pose_info, fill=(255, 255, 0))
            draw.text((x1, y1-30), rotation_info, fill=(255, 255, 0))
            draw.text((x1, y1-10), f"Keypoints: {len(pose.keypoints)}", fill=(255, 255, 0))
        
        return annotated_image
    
    def generate_detailed_report(self, object_poses, roi_bbox, total_detections, roi_detections_count, 
                               main_output_path, viz_path, report_path):
        """Detaylı rapor oluşturma"""
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_detections": total_detections,
                "roi_detections": roi_detections_count,
                "3d_tracked_objects": len(object_poses),
                "roi_bbox": roi_bbox,
                "roi_dimensions": {
                    "width": roi_bbox[2] - roi_bbox[0],
                    "height": roi_bbox[3] - roi_bbox[1]
                }
            },
            "files": {
                "main_visualization": main_output_path,
                "3d_visualization": viz_path,
                "detailed_3d_report": report_path
            },
            "3d_analysis": []
        }
        
        for pose in object_poses:
            # Motion analizi
            motion_vector = self.tracker_3d.motion_tracker.calculate_motion_vector(pose.object_id)
            motion_magnitude = float(np.linalg.norm(motion_vector)) if motion_vector is not None else 0.0
            
            object_analysis = {
                "object_id": pose.object_id,
                "detection_confidence": "High",
                "3d_position": {
                    "x": float(pose.position[0]),
                    "y": float(pose.position[1]), 
                    "z": float(pose.position[2])
                },
                "3d_rotation_degrees": {
                    "roll": float(np.degrees(pose.rotation[0])),
                    "pitch": float(np.degrees(pose.rotation[1])),
                    "yaw": float(np.degrees(pose.rotation[2]))
                },
                "keypoint_analysis": {
                    "total_keypoints": len(pose.keypoints),
                    "avg_confidence": float(np.mean([kp.confidence for kp in pose.keypoints])) if pose.keypoints else 0,
                    "keypoint_types": {
                        "corner_points": len([kp for kp in pose.keypoints if kp.confidence > 0.7]),
                        "feature_points": len([kp for kp in pose.keypoints if 0.5 < kp.confidence <= 0.7]),
                        "edge_points": len([kp for kp in pose.keypoints if kp.confidence <= 0.5])
                    }
                },
                "motion_analysis": {
                    "motion_magnitude": motion_magnitude,
                    "is_moving": motion_magnitude > 1.0,
                    "motion_direction": motion_vector.tolist() if motion_vector is not None else None
                },
                "geometry_estimates": {
                    "bbox_area": (pose.bbox[2] - pose.bbox[0]) * (pose.bbox[3] - pose.bbox[1]),
                    "estimated_depth": float(pose.position[2]),
                    "estimated_volume": self._estimate_object_volume(pose)
                }
            }
            
            report["3d_analysis"].append(object_analysis)
        
        return report
    
    def _estimate_object_volume(self, pose: Object3DPose) -> float:
        """Nesne hacmi tahmini"""
        # Basit hacim tahmini (bbox ve derinlik kullanarak)
        x1, y1, x2, y2 = pose.bbox
        width = x2 - x1
        height = y2 - y1
        depth = pose.position[2] / 10  # Derinliği ölçekle
        
        estimated_volume = width * height * depth
        return float(estimated_volume)
    
    def print_comprehensive_report(self, detailed_report):
        """Kapsamlı raporu terminale yazdır"""
        print("\n" + "="*80)
        print("🏭 ENHANCED 3D METAL DETECTION RAPORU")
        print("="*80)
        
        summary = detailed_report["summary"]
        print(f"📊 ÖZET:")
        print(f"   ├─ Toplam tespit: {summary['total_detections']}")
        print(f"   ├─ ROI içerisindeki tespit: {summary['roi_detections']}")
        print(f"   ├─ 3D tracking yapılan nesne: {summary['3d_tracked_objects']}")
        print(f"   └─ ROI boyutu: {summary['roi_dimensions']['width']}x{summary['roi_dimensions']['height']} px")
        
        print(f"\n📁 ÇIKTI DOSYALARI:")
        files = detailed_report["files"]
        print(f"   ├─ Ana görselleştirme: {files['main_visualization']}")
        print(f"   ├─ 3D görselleştirme: {files['3d_visualization']}")
        print(f"   └─ Detaylı 3D rapor: {files['detailed_3d_report']}")
        
        print(f"\n🎯 3D ANALİZ SONUÇLARI:")
        for i, obj in enumerate(detailed_report["3d_analysis"]):
            print(f"\n   🔹 NESNE {obj['object_id']}:")
            
            pos = obj["3d_position"]
            print(f"      📍 3D Pozisyon: ({pos['x']:.1f}, {pos['y']:.1f}, {pos['z']:.1f})")
            
            rot = obj["3d_rotation_degrees"]
            print(f"      🔄 3D Rotasyon: Roll:{rot['roll']:.1f}° Pitch:{rot['pitch']:.1f}° Yaw:{rot['yaw']:.1f}°")
            
            kp = obj["keypoint_analysis"]
            print(f"      🎯 Keypoints: {kp['total_keypoints']} toplam (Güven: {kp['avg_confidence']:.2f})")
            print(f"         ├─ Köşe noktaları: {kp['keypoint_types']['corner_points']}")
            print(f"         ├─ Özellik noktaları: {kp['keypoint_types']['feature_points']}")
            print(f"         └─ Kenar noktaları: {kp['keypoint_types']['edge_points']}")
            
            motion = obj["motion_analysis"]
            print(f"      🚀 Hareket: {'Evet' if motion['is_moving'] else 'Hayır'} (Magnitude: {motion['motion_magnitude']:.2f})")
            
            geom = obj["geometry_estimates"]
            print(f"      📏 Geometri: Alan:{geom['bbox_area']:.0f}px² Derinlik:{geom['estimated_depth']:.1f} Hacim:{geom['estimated_volume']:.0f}")
        
        print("\n" + "="*80)
        print("🌟 3D TRACKING ÖZELLİKLERİ:")
        print("   ✓ Multi-method keypoint detection (Corner, SIFT, Geometric)")
        print("   ✓ 3D pose estimation with PnP algorithm")
        print("   ✓ Motion tracking and prediction")
        print("   ✓ Real-time visualization")
        print("   ✓ Comprehensive geometric analysis")
        print("="*80)


def main():
    """Ana fonksiyon"""
    print("🚀 Enhanced 3D Metal Detection Sistemi Başlatılıyor...")
    
    # Detector'ı başlat
    detector = Enhanced3DMetalDetector()
    
    # 3D tracking ile tespit yap
    object_poses, output_path, detailed_report = detector.detect_with_3d_tracking()
    
    if object_poses is not None:
        # Kapsamlı raporu yazdır
        detector.print_comprehensive_report(detailed_report)
        
        print(f"\n🎉 İşlem tamamlandı!")
        print(f"📊 {len(object_poses)} nesne için 3D tracking yapıldı")
        print(f"📁 Ana sonuç: {output_path}")
        
    else:
        print("❌ ROI içerisinde tespit edilebilen metal nesne bulunamadı!")


if __name__ == "__main__":
    main()
