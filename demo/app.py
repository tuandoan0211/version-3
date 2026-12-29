"""App demo, dùng các hàm xử lý ảnh trong rice_pipeline.py."""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from rice_pipeline import (
    CONFIG, QUALITY_LABELS, validate_config, select_records, load_pair, read_image, relative_path,
    preprocess_image, segment_image, process_records, apply_standard_length, build_features,
    summarize_features, classification_figure,
)


@st.cache_data(show_spinner="Đang đọc danh sách ảnh...")
def cached_records():
    """Lấy danh sách ảnh trong dự án, xếp ảnh trộn và ảnh test lên đầu."""
    order = {"test": 0, "reference": 1, "batch": 2}
    return sorted(select_records(CONFIG), key=lambda record: (
        record["image_id"] != CONFIG["preview_images"][0], order[record["dataset"]]))


@st.cache_data(show_spinner="Đang đo hạt nguyên mẫu...")
def cached_standard():
    """Đo ảnh hạt nguyên mẫu để lấy chiều dài chuẩn và kích thước ảnh."""
    records = [r for r in cached_records() if r["image_id"] == CONFIG["standard_image"]]
    results = process_records(records, CONFIG)
    lengths = apply_standard_length(results, CONFIG)["standard_length_by_image"]
    if CONFIG["standard_image"] not in lengths:
        return None, None
    return lengths[CONFIG["standard_image"]], max(results[0]["pair"]["gray"].shape)


def sidebar_config():
    """Tạo thanh bên để chỉnh tham số. Chỉ có tác dụng khi đang xem, không sửa vào code."""
    config = dict(CONFIG)
    with st.sidebar.expander("Ngưỡng phân loại", expanded=True):
        config["whole_min"] = st.number_input("Nguyên nếu tỷ lệ chiều dài ≥", 0.01, 2.0, config["whole_min"], 0.05)
        config["broken_max"] = st.number_input("Vỡ nếu tỷ lệ chiều dài <", 0.01, 2.0, config["broken_max"], 0.05)
    with st.sidebar.expander("Tiền xử lý và phân đoạn"):
        config["use_clahe"] = st.checkbox("Tăng tương phản CLAHE", config["use_clahe"])
        config["use_top_hat"] = st.checkbox("Top-Hat cho nền loang sáng", config["use_top_hat"])
        config["use_watershed"] = st.checkbox("Tách hạt dính bằng Watershed", config["use_watershed"])
        config["min_area"] = st.number_input("Diện tích hạt tối thiểu (px²)", 1.0, value=config["min_area"], step=10.0)
        config["max_area"] = st.number_input("Diện tích hạt tối đa (px²)", 1.0, value=config["max_area"], step=100.0)
    return config


def choose_image(source, config):
    """Cho người dùng chọn ảnh có sẵn hoặc tải ảnh lên, rồi tiền xử lý ảnh đó."""
    standard, long_side = cached_standard()
    if source == "Ảnh trong dự án":
        by_id = {r["image_id"]: r for r in cached_records()}
        if not by_id:
            st.info("Chưa có ảnh trong raw_dataset hoặc batch_dataset.")
            return None
        record = by_id[st.selectbox("Chọn ảnh", list(by_id),
                                    format_func=lambda key: f"[{by_id[key]['dataset']}] {by_id[key]['original_file']}")]
        original = read_image(relative_path(config["root"], record["source_path"]))
        same_scale = record["image_id"] in config["same_scale_images"]
        return record, original, load_pair(record, config), standard if same_scale else None
    uploaded = st.file_uploader("Chọn ảnh JPG/JPEG/PNG", type=["jpg", "jpeg", "png"])
    same_scale = st.checkbox("Ảnh chụp cùng độ cao, cùng loại gạo với ảnh hạt nguyên mẫu, không cắt ảnh")
    if uploaded is None:
        st.info("Nên chụp thẳng từ trên xuống, trên nền đen và để các hạt rời nhau.")
        return None
    original = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        st.error("Không giải mã được ảnh tải lên.")
        return None
    record = {"dataset": "upload", "image_id": uploaded.name, "true_label": "", "true_shape": "",
              "original_file": uploaded.name, "source_path": ""}
    same_scale = same_scale and standard is not None
    if same_scale:
        # Ảnh có thể khác độ phân giải nên đưa về cùng cỡ với ảnh mẫu.
        config["target_size"] = (long_side, long_side)
    pair = preprocess_image(original, config)
    scaled = standard * max(pair["gray"].shape) / long_side if same_scale else None
    return record, original, pair, scaled


def main():
    """Hiện kết quả lên trang web."""
    st.set_page_config(page_title="Đánh giá chất lượng gạo", layout="wide")
    st.title("Đánh giá chất lượng gạo bằng xử lý ảnh")
    source = st.sidebar.radio("Nguồn ảnh", ("Ảnh trong dự án", "Tải ảnh lên"))
    config = sidebar_config()
    if not validate_config(config):
        st.error("Tham số chưa đúng. Ngưỡng Vỡ không được lớn hơn ngưỡng Nguyên, diện tích tối thiểu phải nhỏ hơn tối đa.")
        return
    chosen = choose_image(source, config)
    if chosen is None:
        return
    record, original, pair, standard = chosen
    if pair is None:
        st.error("Không đọc được ảnh.")
        return
    if standard:
        config["standard_length_by_image"] = {record["image_id"]: standard}
        st.caption(f"Chiều dài hạt nguyên chuẩn cho ảnh này: {standard:.1f} px.")
    else:
        st.info("Ảnh này chưa có chiều dài chuẩn nên chỉ đếm được số hạt, chưa phân loại được Nguyên/Vỡ.")

    result = {"record": record, "pair": pair, "segmentation": segment_image(pair, config)}
    features = build_features([result], config)
    statistics = summarize_features(features, [result])
    seg, total = result["segmentation"], len(features)
    counts = features["quality_label"].value_counts().reindex(QUALITY_LABELS, fill_value=0)
    columns = st.columns(len(QUALITY_LABELS) + 1)
    columns[0].metric("Tổng số hạt", total)
    for column, label in zip(columns[1:], QUALITY_LABELS):
        column.metric(label, f"{counts[label]/total*100:.1f}%" if total else "–", f"{counts[label]} hạt",
                      delta_color="off", delta_arrow="off")
    notes = [f"Đã loại {len(seg['coins'])} đồng xu."] if seg["coins"] else []
    if record["image_id"] in config["manual_counts"]:
        notes.append(f"Số hạt nhóm tự đếm: {config['manual_counts'][record['image_id']]}.")
    if notes:
        st.caption(" ".join(notes))
    if features.empty:
        st.info("Không tìm thấy hạt nào. Hãy xem lại nền, ánh sáng hoặc các tham số ở thanh bên.")
        return

    left, right = st.columns([3, 2])
    figure = classification_figure(result, features, config)
    left.pyplot(figure)
    plt.close(figure)
    right.subheader("Tỷ lệ chất lượng (%)")
    right.bar_chart(counts / total * 100)
    st.subheader("Các bước xử lý")
    steps = (("Ảnh gốc", cv2.cvtColor(original, cv2.COLOR_BGR2RGB)), ("Ảnh xám đã lọc nhiễu", pair["gray"]),
             ("Top-Hat" if config["use_top_hat"] else "Ảnh xám đưa vào Otsu", seg["source"]), ("Otsu", seg["otsu"]),
             ("Sau Opening/Closing, đã loại đồng xu", seg["closing"]),
             ("Đánh số từng hạt", cv2.cvtColor(seg["numbered"], cv2.COLOR_BGR2RGB)))
    for column, (caption, image) in zip(st.columns(3) + st.columns(3), steps):
        column.image(image, caption=caption)
    st.subheader("Kết quả từng hạt")
    st.dataframe(features, hide_index=True)
    st.subheader("Thống kê ảnh")
    st.dataframe(statistics[statistics["image_id"] != "__ALL__"], hide_index=True)
    st.download_button("Tải features.csv", features.to_csv(index=False).encode("utf-8-sig"),
                       file_name="features.csv", mime="text/csv")
    st.download_button("Tải statistics.csv", statistics.to_csv(index=False).encode("utf-8-sig"),
                       file_name="statistics.csv", mime="text/csv")


if __name__ == "__main__":
    main()
