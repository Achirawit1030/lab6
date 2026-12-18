import gradio as gr
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

MODEL_ID = "microsoft/table-transformer-detection"

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = TableTransformerForObjectDetection.from_pretrained(MODEL_ID).to(device)
model.eval()


def detect_tables(image: Image.Image, threshold: float = 0.7):
    if image is None:
        return None, "กรุณาอัปโหลดรูปภาพเอกสารก่อนครับ"

    rgb_image = image.convert("RGB")
    inputs = processor(images=rgb_image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([rgb_image.size[::-1]], device=device)
    results = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]

    annotated = rgb_image.copy()
    draw = ImageDraw.Draw(annotated)

    detections = []
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        box_coords = [round(x, 2) for x in box.tolist()]
        label_name = model.config.id2label[label.item()]
        score_val = round(score.item(), 3)
        detections.append(f"- {label_name}: conf={score_val}, box={box_coords}")

        x1, y1, x2, y2 = box_coords
        draw.rectangle([x1, y1, x2, y2], outline="#00E5FF", width=4)
        draw.text((x1 + 6, max(0, y1 - 18)), f"{label_name} ({score_val:.2f})", fill="#00E5FF")

    summary = (
        f"Device: {device} | พบ {len(detections)} ตำแหน่ง\n" + "\n".join(detections)
        if detections
        else f"Device: {device} | ไม่พบตารางที่ threshold >= {threshold}"
    )
    return annotated, summary


with gr.Blocks(title="Table Transformer Detection") as demo:
    gr.Markdown("## Homework Chapter 6: Table Detection (Table Transformer)")
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="อัปโหลดรูปเอกสาร/ตาราง")
            threshold_slider = gr.Slider(0.1, 0.99, value=0.7, step=0.05, label="Confidence Threshold")
            run_btn = gr.Button("ตรวจจับตาราง", variant="primary")
        with gr.Column():
            output_img = gr.Image(type="pil", label="ผลลัพธ์ Bounding Box")
            output_text = gr.Textbox(lines=8, label="รายละเอียดการตรวจจับ")

    run_btn.click(fn=detect_tables, inputs=[input_img, threshold_slider], outputs=[output_img, output_text])

if __name__ == "__main__":
    demo.launch()
