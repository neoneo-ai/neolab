//! 引擎服务 sidecar：拉起 `python -m neostudio.launcher`，日志落数据根。

use std::fs::OpenOptions;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

pub struct LaunchSpec {
    pub python: PathBuf,
    pub app_dir: PathBuf,
    pub data_root: PathBuf,
    pub install_dir: PathBuf,
    pub web_dist: PathBuf,
    pub engine_lab: PathBuf,
    pub model_root: PathBuf,
    pub port: u16,
    pub token: String,
}

pub struct Sidecar {
    child: Child,
    pub pid: u32,
}

impl Sidecar {
    pub fn launch(spec: &LaunchSpec) -> Result<Sidecar, String> {
        let log_dir = spec.data_root.join("logs");
        std::fs::create_dir_all(&log_dir).map_err(|e| format!("建日志目录失败：{e}"))?;
        let log_path = log_dir.join("service.log");
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("开日志文件失败：{e}"))?;
        let stdout = log.try_clone().map_err(|e| format!("日志句柄复制失败：{e}"))?;

        let mut cmd = Command::new(&spec.python);
        cmd.arg("-m")
            .arg("neostudio.launcher")
            .arg("--port")
            .arg(spec.port.to_string())
            .arg("--token")
            .arg(&spec.token)
            .current_dir(&spec.app_dir)
            .env("PYTHONPATH", &spec.app_dir)
            .env("NEO_STUDIO_DATA", &spec.data_root)
            .env("NEO_STUDIO_INSTALL_DIR", &spec.install_dir)
            .env("NEO_STUDIO_WEB_DIST", &spec.web_dist)
            .env("NEO_ENGINE_LAB", &spec.engine_lab)
            .env("NEO_MODEL_ROOT", &spec.model_root)
            .env("PYTHONUNBUFFERED", "1")
            // 服务日志是 UTF-8 落盘：不给编码的话 Windows 下中文按 cp936 写，service.log 就是乱码
            .env("PYTHONIOENCODING", "utf-8")
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(log));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW：不闪控制台黑窗
        }
        let child = cmd.spawn().map_err(|e| {
            format!(
                "拉起引擎服务失败：{e}（解释器：{}）",
                spec.python.display()
            )
        })?;
        let pid = child.id();
        Ok(Sidecar { child, pid })
    }

    /// 只收自己拉起的那一路。terminate 之后必须 reap —— 不回收的话关窗固定睡满等待上限。
    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
