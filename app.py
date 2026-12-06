import io
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = 'Organika/sdxl-detector'
st.set_page_config(page_title='AI Image Classifier', page_icon='🔍', layout='centered')

@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID, use_safetensors=True)
    model.eval()
    return processor, model


def classify(image):
    processor, model = load_model()
    inputs = processor(images=image, return_tensors='pt')
    with torch.inference_mode():
        scores = torch.softmax(model(**inputs).logits, dim=-1)[0]
    return {model.config.id2label[i]: float(score) for i, score in enumerate(scores)}

st.title('🔍 AI Image Classifier')
st.subheader('AI-generated or real?')
st.write('Upload an image to estimate whether it was created by AI or by a human.')
upload = st.file_uploader('Choose an image (maximum 20 MB)', type=['jpg', 'jpeg', 'png'])
if upload is not None:
    try:
        if upload.size > 20 * 1024 * 1024:
            raise ValueError('Image exceeds 20 MB.')
        with Image.open(io.BytesIO(upload.getvalue())) as source:
            if source.format not in ('JPEG', 'PNG'):
                raise ValueError('Only JPEG and PNG images are accepted.')
            if source.width * source.height > 40_000_000:
                raise ValueError('Image exceeds 40 megapixels.')
            image = ImageOps.exif_transpose(source).convert('RGB')
        st.image(image, caption=upload.name, use_container_width=True)
        st.caption(f'{image.width} × {image.height} pixels')
        if st.button('Analyze image', type='primary'):
            try:
                with st.spinner('Analyzing image… First run may download the model.'):
                    scores = classify(image)
                ai, real = scores['artificial'], scores['human']
                st.divider()
                if ai >= real:
                    st.warning('Prediction: AI-generated image')
                else:
                    st.success('Prediction: Real / human-created image')
                a, b = st.columns(2)
                a.metric('AI-generated score', f'{ai:.1%}')
                b.metric('Human-created score', f'{real:.1%}')
                st.progress(ai, text='AI-generated score')
                st.progress(real, text='Human-created score')
                if max(ai, real) < 0.7:
                    st.info('Low confidence: this prediction is uncertain.')
                st.caption('Model scores are not calibrated probabilities or proof of authenticity.')
            except Exception as exc:
                st.error('Analysis failed. Check your internet connection on first run and installed dependencies.')
                st.code(str(exc))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f'Invalid image: {exc}')
else:
    st.info('Upload a JPG, JPEG or PNG image to get started.')
# with st.expander('How it works'):
#     st.write('The image is converted to RGB and preprocessed for a pretrained Swin Transformer. The model produces two logits, converted into scores using softmax. The higher score determines the predicted class.')
#     st.write('This educational detector can misclassify edited images, artwork and images from unfamiliar generators. A human-created prediction does not verify camera origin.')
#     st.markdown('[Model credit: Organika/sdxl-detector](https://huggingface.co/Organika/sdxl-detector)')
