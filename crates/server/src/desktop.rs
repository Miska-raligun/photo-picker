//! One process owns the webview, loopback server and scan lifecycle.
use anyhow::Result;
use photo_pick_server::{router, AppState};
use std::sync::atomic::{AtomicBool, Ordering};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::WindowBuilder,
};
use wry::{NewWindowResponse, WebContext, WebViewBuilder};
const ORIGIN: &str = "http://127.0.0.1:27777/";
static UPDATING: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);

enum Ui {
    Ready,
    Popup(String),
    Quit,
}

pub fn message(text: &str) {
    rfd::MessageDialog::new()
        .set_title("PhotoPick")
        .set_description(text)
        .show();
}

fn update() {
    if UPDATING.swap(true, Ordering::SeqCst) {
        message("正在检查或下载更新。");
        return;
    }
    std::thread::spawn(|| {
        let result = crate::update::check(|summary| {
            rfd::MessageDialog::new()
                .set_title("PhotoPick")
                .set_description(summary)
                .set_buttons(rfd::MessageButtons::YesNo)
                .show()
                == rfd::MessageDialogResult::Yes
        });
        match result {
            Ok(s) if !s.is_empty() => {
                if s.starts_with("已安装") {
                    INSTALLED.store(true, Ordering::SeqCst);
                }
                message(&s)
            }
            Ok(_) => {}
            Err(e) => message(&format!("更新失败：{e}")),
        }
        UPDATING.store(false, Ordering::SeqCst);
    });
}

pub async fn run() -> Result<()> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:27777")
        .await
        .map_err(|e| {
            anyhow::anyhow!("请检查 PhotoPick 是否已经启动，或端口 27777 是否占用。{e}")
        })?;
    let token = uuid::Uuid::new_v4().to_string();
    let mut state = AppState::new();
    state.api_token = Some(token.clone().into());
    state.load_from_disk().await;
    let app = router(state.clone());
    let (stop, done) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = done.await;
            })
            .await
    });
    let events = EventLoopBuilder::<Ui>::with_user_event().build();
    let window = WindowBuilder::new()
        .with_title("PhotoPick")
        .with_inner_size(LogicalSize::new(1280., 850.))
        .with_min_inner_size(LogicalSize::new(820., 580.))
        .build(&events)?;
    let profile = dirs::data_local_dir()
        .ok_or_else(|| anyhow::anyhow!("LocalAppData unavailable"))?
        .join("PhotoPick/WebView");
    let mut ctx = WebContext::new(Some(profile));
    let mut init = format!(
        r#"if(location.origin+'/'==='{}') {{
      document.cookie='photo_pick_token={}; Path=/api; SameSite=Strict';
      window.photoPickDesktop=true;
      window.photoPickExe={};
    }}"#,
        ORIGIN, token, serde_json::to_string(&std::env::current_exe()?)?
    );
    if std::env::var("PHOTO_PICK_SMOKE").as_deref() == Ok("1") {
        init.push_str(
            r#"
        addEventListener('DOMContentLoaded',async()=>{
            if (!(await fetch('/api/info')).ok) return;
            const result=await fetch('/api/models/install',{
                method:'POST',headers:{'Content-Type':'application/json'},body:'null'
            });
            const models=await result.json();
            if (!models.clip || !models.face) return;
            const id=setInterval(()=>{
                const config=document.querySelector('textarea[aria-label="mcp.json"]');
                if (!config) {
                    document.querySelector('.bridge-indicator')?.click();
                    return;
                }
                const server=JSON.parse(config.value).mcpServers.photopick;
                if (server.command===window.photoPickExe && server.wake && !server.env &&
                    server.args.join(' ')==='mcp --kagura' && document.querySelector('.studio-nav [data-update]')) {
                    clearInterval(id);window.ipc.postMessage('ready');
                }
            },200);
        });"#,
        );
    }
    let proxy = events.create_proxy();
    let popup = proxy.clone();
    let view = WebViewBuilder::new_with_web_context(&mut ctx)
        .with_initialization_script(init)
        .with_navigation_handler(|url| url.starts_with(ORIGIN))
        .with_new_window_req_handler(move |url, _| {
            if url.starts_with(ORIGIN) {
                let _ = popup.send_event(Ui::Popup(url));
            }
            NewWindowResponse::Deny
        })
        .with_ipc_handler(move |req| {
            if !req.uri().to_string().starts_with(ORIGIN) {
                return;
            }
            match req.body().as_str() {
                "ready" => {
                    let _ = proxy.send_event(Ui::Ready);
                }
                "check-update" => {
                    if INSTALLED.load(Ordering::SeqCst) {
                        message("请重启 PhotoPick 和 MCP 加载新版。")
                    } else {
                        update()
                    }
                }
                _ => {}
            }
        })
        .with_url(ORIGIN)
        .build(&window)?;
    let mut shutdown = Some((stop, task, state, events.create_proxy()));
    let mut children = std::collections::HashMap::new();
    events.run(move |event, target, flow| {
        let _ = &view;
        *flow = ControlFlow::Wait;
        match event {
            Event::UserEvent(Ui::Ready) => window.set_title("PhotoPick - Ready"),
            Event::UserEvent(Ui::Quit) => *flow = ControlFlow::Exit,
            Event::UserEvent(Ui::Popup(url)) => {
                if let Ok(child) = WindowBuilder::new().with_title("PhotoPick").build(target) {
                    if let Ok(content) = WebViewBuilder::new_with_web_context(&mut ctx)
                        .with_navigation_handler(|s| s.starts_with(ORIGIN))
                        .with_new_window_req_handler(|_, _| NewWindowResponse::Deny)
                        .with_url(url)
                        .build(&child)
                    {
                        children.insert(child.id(), (content, child));
                    }
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } if window_id != window.id() => {
                children.remove(&window_id);
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if UPDATING.load(Ordering::SeqCst) {
                    message("请等待更新结束再退出。");
                    return;
                }
                if let Some((stop, task, state, proxy)) = shutdown.take() {
                    children.clear();
                    window.set_visible(false);
                    tokio::spawn(async move {
                        let _ = stop.send(());
                        state.cancel_all_runs().await;
                        let _ = tokio::time::timeout(std::time::Duration::from_secs(8), task).await;
                        state.persist_runs().await;
                        let _ = proxy.send_event(Ui::Quit);
                    });
                }
            }
            _ => {}
        }
    })
}
