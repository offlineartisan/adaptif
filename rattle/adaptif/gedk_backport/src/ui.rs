use gedk::prelude::*;

/// Minimal headless-safe GEDK view reporting active `adaptif` filter configuration.
pub struct AdaptifView {
    pub backend: &'static str,
    pub active_filter: &'static str,
    pub precision: &'static str,
    pub mode: &'static str,
    pub window_size: usize,
    pub block_size: usize,
    pub samples: usize,
}

impl Default for AdaptifView {
    fn default() -> Self {
        Self {
            backend: "rust",
            active_filter: "rls",
            precision: "f64",
            mode: "sample",
            window_size: 8,
            block_size: 1,
            samples: 32768,
        }
    }
}

impl Render for AdaptifView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "adaptif [{}] filter={} {} mode={} M={} block={} N={}",
            self.backend,
            self.active_filter,
            self.precision,
            self.mode,
            self.window_size,
            self.block_size,
            self.samples,
        ))
    }
}
