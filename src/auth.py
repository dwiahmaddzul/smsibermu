"""
Modul otentikasi sederhana berbasis PBKDF2-HMAC-SHA256.

Tidak menambah dependency eksternal (`hashlib` + `json` builtin). Cocok untuk
deployment single-laptop / intranet kantor di skala UMKM. Untuk deployment
publik / cloud, ganti dengan streamlit-authenticator atau OIDC.

User store: `auth_users.json` di root proyek. Format:
    {
        "users": {
            "username": {
                "role": "admin" | "manager",
                "salt_hex": "...",
                "hash_hex": "..."
            }
        }
    }
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Optional

import streamlit as st


# Lokasi file user store
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUTH_FILE = PROJECT_ROOT / "auth_users.json"

# PBKDF2 parameter
PBKDF2_ITERATIONS = 200_000


# =========================================================
# Hashing primitives
# =========================================================
def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    """Hash password menggunakan PBKDF2-HMAC-SHA256.

    Returns (hash_hex, salt_hex). Jika salt_hex None, generate baru.
    """
    if salt_hex is None:
        salt = secrets.token_bytes(16)
        salt_hex = salt.hex()
    else:
        salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return digest.hex(), salt_hex


def verify_password(password: str, hash_hex: str, salt_hex: str) -> bool:
    """Verifikasi password vs hash tersimpan (constant-time)."""
    computed, _ = hash_password(password, salt_hex)
    return secrets.compare_digest(computed, hash_hex)


# =========================================================
# User store
# =========================================================
def _default_users() -> dict:
    """User default — dijalankan jika auth_users.json belum ada.

    Username/password default (HARUS DIGANTI di produksi):
        admin / admin123       -> akses admin (semua halaman)
        manajer / manajer123   -> akses manajer (Dashboard Manajer saja)
    """
    out = {"users": {}}
    for username, password, role in [
        ("admin", "admin123", "admin"),
        ("manajer", "manajer123", "manager"),
    ]:
        h, s = hash_password(password)
        out["users"][username] = {"role": role, "hash_hex": h, "salt_hex": s}
    return out


def load_users() -> dict:
    """Load user store; auto-generate dengan default jika belum ada."""
    if not AUTH_FILE.exists():
        AUTH_FILE.write_text(json.dumps(_default_users(), indent=2))
    return json.loads(AUTH_FILE.read_text())


def authenticate(username: str, password: str) -> Optional[str]:
    """Verifikasi credentials → return role atau None."""
    store = load_users()
    user = store.get("users", {}).get(username)
    if not user:
        return None
    if verify_password(password, user["hash_hex"], user["salt_hex"]):
        return user["role"]
    return None


# =========================================================
# Streamlit integration
# =========================================================
SESSION_KEY_USER = "_auth_user"
SESSION_KEY_ROLE = "_auth_role"


def current_user() -> Optional[dict]:
    """Return {'username': ..., 'role': ...} atau None bila belum login."""
    if SESSION_KEY_USER in st.session_state and SESSION_KEY_ROLE in st.session_state:
        return {
            "username": st.session_state[SESSION_KEY_USER],
            "role": st.session_state[SESSION_KEY_ROLE],
        }
    return None


def login_widget(title: str = "🔐 Login"):
    """Render form login. Set session_state dan rerun bila sukses."""
    st.markdown(f"## {title}")
    st.caption("Silakan masuk untuk mengakses dashboard.")

    with st.form("login_form"):
        username = st.text_input("Username", placeholder="admin / manajer")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Masuk", type="primary", use_container_width=True)

    if submit:
        role = authenticate(username.strip(), password)
        if role:
            st.session_state[SESSION_KEY_USER] = username.strip()
            st.session_state[SESSION_KEY_ROLE] = role
            st.success(f"Berhasil login sebagai **{username}** (role: {role}).")
            st.rerun()
        else:
            st.error("Username atau password salah.")

    with st.expander("ℹ️ Kredensial default (demo)"):
        st.markdown(
            "**Admin** — username: `admin`, password: `admin123` "
            "(akses ke semua halaman termasuk training & manajemen data)\n\n"
            "**Manajer** — username: `manajer`, password: `manajer123` "
            "(akses ke Dashboard Manajer saja)\n\n"
            "_Ganti password default melalui pengeditan `auth_users.json` "
            "atau panel Admin > Pengguna._"
        )


def require_auth(allowed_roles: Optional[list[str]] = None):
    """Guard halaman. Hentikan rendering bila user tidak punya akses.

    Parameters
    ----------
    allowed_roles : list of "admin" | "manager"
        None = cukup login (role apapun OK).
    """
    user = current_user()
    if not user:
        login_widget()
        st.stop()

    if allowed_roles and user["role"] not in allowed_roles:
        st.error(
            f"⛔ Akses ditolak. Halaman ini memerlukan role: "
            f"**{', '.join(allowed_roles)}**. Anda login sebagai "
            f"**{user['username']}** (role: {user['role']})."
        )
        st.caption("Silakan logout dan masuk dengan akun yang sesuai.")
        logout_button()
        st.stop()


def logout_button(label: str = "🚪 Logout"):
    """Tombol logout untuk sidebar."""
    if st.button(label, use_container_width=True):
        for k in (SESSION_KEY_USER, SESSION_KEY_ROLE):
            st.session_state.pop(k, None)
        st.rerun()


def sidebar_user_info():
    """Tampilkan info user + tombol logout di sidebar."""
    user = current_user()
    if not user:
        return
    with st.sidebar:
        st.divider()
        st.markdown(f"👤 **{user['username']}**")
        role_label = "Admin" if user["role"] == "admin" else "Manajer"
        st.caption(f"Role: {role_label}")
        logout_button()


# =========================================================
# User management (untuk panel Admin)
# =========================================================
def add_user(username: str, password: str, role: str) -> None:
    """Tambah user baru."""
    if role not in ("admin", "manager"):
        raise ValueError(f"Role tidak valid: {role}")
    store = load_users()
    if username in store["users"]:
        raise ValueError(f"Username sudah ada: {username}")
    h, s = hash_password(password)
    store["users"][username] = {"role": role, "hash_hex": h, "salt_hex": s}
    AUTH_FILE.write_text(json.dumps(store, indent=2))


def change_password(username: str, new_password: str) -> None:
    """Ganti password user."""
    store = load_users()
    if username not in store["users"]:
        raise ValueError(f"User tidak ditemukan: {username}")
    h, s = hash_password(new_password)
    store["users"][username]["hash_hex"] = h
    store["users"][username]["salt_hex"] = s
    AUTH_FILE.write_text(json.dumps(store, indent=2))


def delete_user(username: str) -> None:
    """Hapus user."""
    store = load_users()
    if username not in store["users"]:
        raise ValueError(f"User tidak ditemukan: {username}")
    if len([u for u in store["users"].values() if u["role"] == "admin"]) == 1 \
            and store["users"][username]["role"] == "admin":
        raise ValueError("Tidak bisa menghapus admin terakhir.")
    del store["users"][username]
    AUTH_FILE.write_text(json.dumps(store, indent=2))


def list_users() -> list[dict]:
    """List semua user (tanpa hash) untuk panel admin."""
    store = load_users()
    return [
        {"username": u, "role": d["role"]}
        for u, d in store["users"].items()
    ]
