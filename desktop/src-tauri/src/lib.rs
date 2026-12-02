//! The desktop shell: a window for the React UI, plus the Python backend (server.py) as a child process.
//!
//! The backend is started on launch unless something already listens on the port (e.g. a
//! `python server.py` you started yourself), and stopped when the app exits.
//!
//! Environment overrides:
//!   MEMORY_AGENT_DIR     folder with server.py   (default: two levels up from src-tauri)
//!   MEMORY_AGENT_PYTHON  Python to run it with   (default: <dir>/.venv, then python3)
//!   MEMORY_AGENT_PORT    port to serve on        (default: 8765)

use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

use serde::Serialize;
use tauri::{Manager, RunEvent};

#[derive(Clone, Serialize)]
struct BackendInfo {
    url: String,
    started_by_app: bool,
    error: Option<String>,
}

struct Backend {
    info: BackendInfo,
    child: Mutex<Option<Child>>,
}

fn project_dir() -> PathBuf {
    std::env::var_os("MEMORY_AGENT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(".."))
}

fn python(dir: &Path) -> PathBuf {
    if let Some(path) = std::env::var_os("MEMORY_AGENT_PYTHON") {
        return path.into();
    }
    let venv = if cfg!(windows) {
        dir.join(".venv").join("Scripts").join("python.exe")
    } else {
        dir.join(".venv").join("bin").join("python")
    };
    if venv.exists() {
        venv
    } else {
        PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
    }
}

fn start_backend(port: u16) -> Backend {
    let url = format!("http://127.0.0.1:{port}");
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    if TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok() {
        let info = BackendInfo { url, started_by_app: false, error: None };
        return Backend { info, child: Mutex::new(None) };
    }

    let dir = project_dir();
    let python = python(&dir);
    let spawned = Command::new(&python)
        .arg("server.py")
        .arg("--port")
        .arg(port.to_string())
        .current_dir(&dir)
        .spawn();
    match spawned {
        Ok(child) => {
            let info = BackendInfo { url, started_by_app: true, error: None };
            Backend { info, child: Mutex::new(Some(child)) }
        }
        Err(e) => {
            let error = format!("Could not run {} server.py in {}: {e}", python.display(), dir.display());
            let info = BackendInfo { url, started_by_app: false, error: Some(error) };
            Backend { info, child: Mutex::new(None) }
        }
    }
}

#[tauri::command]
fn backend_info(backend: tauri::State<'_, Backend>) -> BackendInfo {
    backend.info.clone()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = std::env::var("MEMORY_AGENT_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8765);

    let app = tauri::Builder::default()
        .manage(start_backend(port))
        .invoke_handler(tauri::generate_handler![backend_info])
        .build(tauri::generate_context!())
        .expect("error while building the app");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(mut child) = handle.state::<Backend>().child.lock().unwrap().take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    });
}
