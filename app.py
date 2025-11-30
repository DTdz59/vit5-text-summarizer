import os
import re
import torch
import streamlit as st
from transformers import T5ForConditionalGeneration, T5Tokenizer
import PyPDF2
import docx
# ==========================
# 1. LOAD MODEL ĐÃ TRAIN
# ==========================

# SỬA LẠI CHO ĐÚNG THƯ MỤC MODEL CỦA BẠN
MODEL_DIR = "./vit5-instruction-tuned"  

if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Không tìm thấy thư mục model: {MODEL_DIR}")

device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource(show_spinner=True)
def load_model_and_tokenizer(model_dir: str):
    tokenizer = T5Tokenizer.from_pretrained(model_dir, use_fast=False, legacy=True)
    model = T5ForConditionalGeneration.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer(MODEL_DIR)
MAX_SRC_LEN = 512  # max token input cho encoder


# ==========================
# 2. HÀM CẮT THEO ĐỘ DÀI (XẤP XỈ SỐ TOKEN BẰNG SỐ TỪ)
# ==========================

def truncate_to_target_tokens(text: str, target_tokens: int, tolerance: int = 10) -> str:
    """
    Cắt text sao cho:
      - số từ gần target_tokens (xấp xỉ “token”)
      - ưu tiên cắt ở cuối câu (. ? !)
    """
    words = text.strip().split()
    if len(words) <= target_tokens:
        return text.strip()

    # cho phép dài hơn target một chút để có chỗ cắt
    max_idx = min(len(words), target_tokens + tolerance)
    candidate_words = words[:max_idx]
    candidate_text = " ".join(candidate_words)

    # tìm vị trí dấu câu
    sentence_end_pattern = re.compile(r"[\.!?]")
    ends = [m.end() for m in sentence_end_pattern.finditer(candidate_text)]

    if ends:
        # vị trí “ước lượng” tương ứng target_tokens
        approx_pos = int(len(candidate_text) * target_tokens / max_idx)

        chosen_end = None
        for e in ends:
            if e <= approx_pos:
                chosen_end = e
        if chosen_end is None:
            chosen_end = ends[-1]

        truncated = candidate_text[:chosen_end].strip()
        return truncated

    # nếu không có dấu câu thì cắt cứng theo số từ
    truncated = " ".join(words[:target_tokens])
    return truncated.strip()

# ==========================
# 2b. ĐỌC FILE UPLOAD (TXT / PDF / DOCX)
# ==========================
def read_uploaded_file(uploaded_file) -> str:
    """
    Trả về text từ file .txt / .pdf / .docx.
    Gộp lại 1 hàm cho gọn.
    """
    filename = uploaded_file.name
    ext = os.path.splitext(filename)[1].lower()

    # TXT
    if ext == ".txt":
        data = uploaded_file.read()
        if isinstance(data, bytes):
            return data.decode("utf-8", errors="ignore")
        return str(data)

    # PDF
    if ext == ".pdf":
        uploaded_file.seek(0)
        reader = PyPDF2.PdfReader(uploaded_file)
        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(pages_text)

    # DOCX
    if ext == ".docx":
        uploaded_file.seek(0)
        document = docx.Document(uploaded_file)
        paragraphs = [p.text for p in document.paragraphs]
        return "\n".join(paragraphs)

    # nếu loại file lạ
    raise ValueError(f"Định dạng file không hỗ trợ: {ext}")

# ==========================
# 3. HÀM TÓM TẮT VỚI ĐỘ DÀI TUỲ CHỌN
# ==========================

@torch.no_grad()
def summarize_with_length(text: str, length_label: str) -> str:
    """
    length_label: 'short' (~40), 'medium' (~80), 'long' (~180)
    """
    if not text or not text.strip():
        return "⚠ Vui lòng nhập nội dung."

    length_label = (length_label or "medium").lower()
    if length_label == "short":
        target_tokens = 40
    elif length_label == "long":
        target_tokens = 180
    else:
        target_tokens = 80

    instruction = "Tóm tắt đoạn văn sau."

    src = f"Hãy làm theo hướng dẫn sau.\n\nYêu cầu: {instruction}\n\nĐầu vào: {text}\n\nTrả lời:"

    enc = tokenizer(
        src,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SRC_LEN,
    ).to(device)

    # generate dư ra xíu rồi cắt lại
    max_new = target_tokens + 40
    min_new = max(10, target_tokens - 10)

    output_ids = model.generate(
        **enc,
        max_new_tokens=max_new,
        min_length=min_new,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )

    raw_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    final_text = truncate_to_target_tokens(raw_text, target_tokens=target_tokens, tolerance=15)
    return final_text


# ==========================
# 4. STREAMLIT UI
# ==========================

def main():
    import base64

    # hàm load ảnh thành base64
    def load_logo(path):
        with open(path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()

    # load logo (đảm bảo file logo.png tồn tại)
    logo_base64 = load_logo(r"C:\Projects\graph2text_DL\vit5-instruction-tuned\images.png")

    st.set_page_config(page_title="Tóm tắt văn bản - ViT5", layout="wide")

    st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:14px;">
        <img src="data:image/png;base64,{logo_base64}" width="48">
        <h1 style="margin:0; padding:0;">Text2Graph: Ứng dụng Tóm tắt Văn bản Tiếng Việt với ViT5</h1>
    </div>
    """,
    unsafe_allow_html=True
)
    
    st.write("Chọn độ dài tóm tắt, nhập văn bản hoặc tải file để tóm tắt nội dung.")

    with st.sidebar:
        st.header("Tuỳ chọn tóm tắt")
        length_option = st.radio(
            "Độ dài tóm tắt",
            options=["Short ", "Medium ", "Long "],
            index=1,
        )

        # map text -> nhãn nội bộ
        if "Short" in length_option:
            length_label = "short"
        elif "Long" in length_option:
            length_label = "long"
        else:
            length_label = "medium"

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Nhập văn bản")
        input_text = st.text_area(
            "Dán nội dung cần tóm tắt:",
            height=300,
            placeholder="Dán đoạn văn bản tiếng Việt vào đây...",
        )

        st.markdown("**Hoặc** tải file 📄")
        uploaded_file = st.file_uploader(
            "Chọn file văn bản",
            type=["txt", "pdf", "docx"],   # gộp chung, không ghi đuôi ra label
        )

        if st.button("Tóm tắt", type="primary"):
            text = ""

            if uploaded_file is not None:
                try:
                    text = read_uploaded_file(uploaded_file)
                except Exception as e:
                    st.error(f"Lỗi đọc file: {e}")
                    return

            # Nếu không có file hoặc file rỗng, dùng text trong ô nhập
            if not text:
                text = input_text or ""

            if not text.strip():
                st.warning("Vui lòng nhập văn bản hoặc tải file trước.")
            else:
                with st.spinner("Đang tóm tắt..."):
                    summary = summarize_with_length(text, length_label)
                st.session_state["last_summary"] = summary

    with col2:
        st.subheader("Kết quả tóm tắt")
        summary_text = st.session_state.get("last_summary", "")
        st.text_area(
            "Tóm tắt:",
            value=summary_text,
            height=300,
        )


if __name__ == "__main__":
    main()
