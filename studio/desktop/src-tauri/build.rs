fn main() {
    // 换图标必须重编 exe 资源：tauri-build 只把 tauri.conf.json 与 capabilities 报进 rerun-if-changed，
    // icons/icon.ico 变了不会触发 build.rs 重跑 —— 新图标静默不进 exe，窗口图标那条警告原样留着。
    println!("cargo:rerun-if-changed=icons/icon.ico");
    // permissions/ 是 app 层 ACL manifest 的源头（tauri-build 只在它已存在时才自己报这条），
    // 首次创建时 cargo 看不到这条监视，ACL 就不会重算 —— 显式补上。
    println!("cargo:rerun-if-changed=permissions");
    tauri_build::build()
}

