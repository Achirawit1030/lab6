# Homework: การพัฒนาโปรแกรมฝังลูกข่ายร่วมกับ AI Model (Chapter 6)

- **ชื่อ-นามสกุล:** อชิรวิชญ์ ราญรอน
- **รหัสนักศึกษา:** 6814951030
- **โมเดล AI ที่ใช้:** `microsoft/table-transformer-detection` ([Hugging Face](https://huggingface.co/microsoft/table-transformer-detection))

## รายละเอียดการทำงานของแอปพลิเคชัน
แอปพลิเคชันเว็บด้วย Gradio (`app.py`) สำหรับตรวจจับตำแหน่งตารางในรูปภาพเอกสาร โดยแปลงภาพเป็น RGB ส่งเข้า `AutoImageProcessor` และ `TableTransformerForObjectDetection` จากนั้นวาดกรอบ Bounding Box พร้อมค่าความมั่นใจและสรุปพิกัดบนหน้าเว็บ สามารถปรับค่า Confidence Threshold ได้แบบเรียลไทม์

## วิธีติดตั้งและการรันโปรแกรม
```powershell
cd Chapter6
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
