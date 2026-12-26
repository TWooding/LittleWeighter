//! Entry point for standalone mode — run via `cargo truce run`.

use little_weighter::Plugin;

fn main() {
    truce_standalone::run::<Plugin>();
}
