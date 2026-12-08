import os
from PIL import Image

def convert_visdrone_to_yolo(base_path, split):
    img_dir = os.path.join(base_path, split, "images")
    ann_dir = os.path.join(base_path, split, "annotations")
    save_dir = os.path.join(base_path, split, "labels") # 새 폴더
    os.makedirs(save_dir, exist_ok=True)

    for ann_file in os.listdir(ann_dir):
        if not ann_file.endswith('.txt'): continue
        img_path = os.path.join(img_dir, ann_file.replace('.txt', '.jpg'))
        if not os.path.exists(img_path): continue
        
        w, h = Image.open(img_path).size
        with open(os.path.join(ann_dir, ann_file), 'r') as f:
            lines = f.readlines()
        
        yolo_lines = []
        for line in lines:
            parts = line.strip().split(',')
            # VisDrone: lx, ly, bw, bh, score, category, ...
            cls = int(parts[5])
            if cls == 0 or cls >= 11: continue # 무시할 클래스 제외
            
            lx, ly, bw, bh = map(float, parts[:4])
            xc, yc = (lx + bw/2) / w, (ly + bh/2) / h
            nw, nh = bw / w, bh / h
            yolo_lines.append(f"{cls-1} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        
        with open(os.path.join(save_dir, ann_file), 'w') as f:
            f.write('\n'.join(yolo_lines))
    print(f">>> {split} 라벨 변환 완료!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert VisDrone train and validation labels to YOLO format.")
    parser.add_argument("dataset", help="Directory containing both VisDrone splits")
    base = parser.parse_args().dataset
    convert_visdrone_to_yolo(base, "VisDrone2019-DET-train")
    convert_visdrone_to_yolo(base, "VisDrone2019-DET-val")
