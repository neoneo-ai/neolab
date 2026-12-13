//! 宿主服务 sidecar：拉起 `node <host>/dist/host.js`，日志落数据根。
//!
//! 阶段 2 起后端是 Node 宿主（studio/host），Python 参照栈退役；
//! 引擎（python -m neolab.core.server）由 Node 宿主自己拉起，壳不再经手解释器。

use std::fs::OpenOptions;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

pub struct LaunchSpec {
    pub node: PathBuf,
    pub host_dir: PathBuf,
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

        let entry = spec.host_dir.join("dist").join("host.js");
        let mut cmd = Command::new(&spec.node);
        cmd.arg(&entry)
            .arg("--port")
            .arg(spec.port.to_string())
            .arg("--token")
            .arg(&spec.token)
            .current_dir(&spec.host_dir)
            .env("NEO_STUDIO_DATA", &spec.data_root)
            .env("NEO_STUDIO_INSTALL_DIR", &spec.install_dir)
            .env("NEO_STUDIO_WEB_DIST", &spec.web_dist)
            .env("NEO_ENGINE_LAB", &spec.engine_lab)
            .env("NEO_MODEL_ROOT", &spec.model_root)
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(log));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW：不闪控制台黑窗
        }
        let child = cmd.spawn().map_err(|e| {
            format!(
                "拉起宿主服务失败：{e}（node：{}）",
                spec.node.display()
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