import streamlit as st
import sqlite3
import cv2
import numpy as np
from PIL import Image
import io

# ---------- Database Setup ----------
conn = sqlite3.connect('users.db', check_same_thread=False)
cur = conn.cursor()
cur.execute('''CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT
)''')
conn.commit()

# ---------- Helper Functions ----------
def add_user(username, password):
    try:
        cur.execute("INSERT INTO users (username, password) VALUES (?,?)", (username, password))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(username, password):
    cur.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    return cur.fetchone()

# ---------- Image Filters ----------
def cartoon_2d(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(img, 9, 300, 300)
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return cartoon

def cartoon_3d(img):
    return cv2.stylization(img, sigma_s=150, sigma_r=0.25)

def anime(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 10)
    color = cv2.bilateralFilter(img, 9, 250, 250)
    anime_img = cv2.bitwise_and(color, color, mask=edges)
    return anime_img

def pencil_sketch(img):
    gray, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return sketch

def oil_paint(img):
    return cv2.xphoto.oilPainting(img, 7, 1)

def comic_book(img):
    edges = cv2.Canny(img, 100, 200)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_or(img, edges)

styles = {
    "Cartoon 2D": cartoon_2d,
    "Cartoon 3D": cartoon_3d,
    "Anime": anime,
    "Pencil Sketch": pencil_sketch,
    "Oil Painting": oil_paint,
    "Comic Book": comic_book
}

# ---------- Streamlit Pages ----------
st.title("🎨 AI-Based Image Transformation Tool")

menu = ["Login", "Signup"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Signup":
    st.subheader("Create a New Account")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Signup"):
        if add_user(username, password):
            st.success("Account created successfully!")
        else:
            st.error("Username already exists!")

elif choice == "Login":
    st.subheader("Login to Continue")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        user = login_user(username, password)
        if user:
            st.success(f"Welcome {username}!")
            st.session_state["logged_in"] = True
        else:
            st.error("Invalid credentials!")

if st.session_state.get("logged_in", False):
    st.header("Select Image Style and Upload Image")

    selected_style = st.selectbox("Choose a Style", list(styles.keys()))
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

        if st.button("Apply Style"):
            processed_img = styles[selected_style](img)
            st.image([cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                      cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)],
                     caption=["Original", selected_style], width=300)

            result = Image.fromarray(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
            buf = io.BytesIO()
            result.save(buf, format="PNG")
            byte_im = buf.getvalue()
            st.download_button(label="Download Result", data=byte_im,
                               file_name=f"{selected_style.lower().replace(' ','_')}.png",
                               mime="image/png")
