struct TestHandler {
    rivers: bool,
}

impl HttpHandler for TestHandler {
    fn has_rivers(&self) -> bool {
        self.rivers
    }

    fn terrain(&mut self, q: &TerrainQuery) -> RouteResult {
        assert_eq!(q.shape(), (3, 5));
        assert_eq!((q.i1, q.j1, q.scale, q.seed), (-1, 4, 2, Some(u64::MAX)));
        let (h, w) = q.shape();
        RouteResult::Reply(
            Response::from_data(vec![0; h * w * 18])
                .with_header(header("Content-Type", "application/octet-stream"))
                .with_header(header("X-Height", &h.to_string()))
                .with_header(header("X-Width", &w.to_string())),
        )
    }

    fn domains(&mut self, bpp: f64, vmpb: f64) -> RouteResult {
        RouteResult::Reply(json_reply(
            200,
            json!({
                "planner": if self.rivers { "continental-v2" } else { "none" },
                "blocks_per_pixel": bpp,
                "vertical_mpb": vmpb,
                "domains": [],
            }),
        ))
    }

    fn overview(&mut self, q: &OverviewQuery) -> RouteResult {
        RouteResult::Reply(json_reply(
            200,
            json!({"domain": [q.di, q.dj], "mode": q.mode}),
        ))
    }
}

fn unwrap_reply(res: RouteResult) -> Reply {
    match res {
        RouteResult::Reply(r) => r,
        RouteResult::Fatal(e) => panic!("unexpected fatal error: {e}"),
    }
}

#[test]
fn api_contract() {
    let mut h = TestHandler { rivers: false };
    let response = unwrap_reply(route(&mut h, "/terrain?i1=-1&j1=4&i2=2&j2=9&scale=2&seed=-1"));
    assert_eq!(response.status_code().0, 200);
    for (name, value) in [
        ("X-Height", "3"),
        ("X-Width", "5"),
        ("Content-Type", "application/octet-stream"),
    ] {
        assert!(
            response
                .headers()
                .iter()
                .any(|hdr| hdr.field.equiv(name) && hdr.value.as_str() == value)
        );
    }
    assert_eq!(unwrap_reply(route(&mut h, "/health")).status_code().0, 200);
    assert_eq!(
        unwrap_reply(route(&mut h, "/map/domains?bpp=2.5&vmpb=5")).status_code().0,
        200
    );
    assert_eq!(
        unwrap_reply(route(&mut h, "/map/overview?di=1&dj=-2&mode=auto")).status_code().0,
        200
    );
    // continent overview mode requires rivers=true
    assert_eq!(
        unwrap_reply(route(&mut h, "/map/overview?di=0&dj=0&mode=continent"))
            .status_code()
            .0,
        400
    );
    h.rivers = true;
    assert_eq!(
        unwrap_reply(route(&mut h, "/map/overview?di=0&dj=0&mode=continent"))
            .status_code()
            .0,
        200
    );
    for p in [
        "",
        "i1=0&j1=0&i2=1&j2=1&scale=0",
        "i1=1&j1=0&i2=1&j2=1",
        "i1=-2147483648&i2=2147483647&j1=0&j2=1",
    ] {
        assert_eq!(
            unwrap_reply(route(&mut h, &format!("/terrain?{p}")))
                .status_code()
                .0,
            400
        );
    }
}

fn default_serve_opts() -> Options {
    Options {
        host: "127.0.0.1".into(),
        port: 8000,
        model_dir: None,
        decoder_weights: None,
        base_weights: None,
        coarse_weights: None,
        latent_batch: None,
        decoder_batch: None,
        cache_mb: None,
        seed: 12345,
        noise: None,
        tectonic_bpp: None,
        plains_bias: 0,
        rivers: false,
        bpp: DEFAULT_BPP,
        vmpb: DEFAULT_VMPB,
        cache_dir: None,
        warmup: false,
    }
}

#[test]
fn standalone_serve_options_resolve_model_dir_and_noise() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("oxi-serve-opts-{stamp}"));
    std::fs::create_dir_all(dir.join("coarse_model")).unwrap();
    std::fs::write(dir.join("proposed.safetensors"), b"").unwrap();
    std::fs::write(dir.join("96L2.safetensors"), b"").unwrap();
    std::fs::write(dir.join("coarse_model/diffusion_pytorch_model.safetensors"), b"").unwrap();

    let mut opts = default_serve_opts();
    opts.model_dir = Some(dir.clone());
    let (dec, coarse, base) = opts.resolve_weights(None).unwrap();
    assert_eq!(dec, dir.join("proposed.safetensors"));
    assert_eq!(base, dir.join("96L2.safetensors"));
    assert_eq!(coarse, dir.join("coarse_model/diffusion_pytorch_model.safetensors"));

    // Explicit paths override --model-dir.
    opts.base_weights = Some(PathBuf::from("/custom/base.safetensors"));
    let (dec2, _, base2) = opts.resolve_weights(Some(Path::new("/custom/dec.safetensors"))).unwrap();
    assert_eq!(dec2, PathBuf::from("/custom/dec.safetensors"));
    assert_eq!(base2, PathBuf::from("/custom/base.safetensors"));

    // Noise resolution: default perlin, tectonic via --noise or --tectonic-bpp.
    assert_eq!(opts.resolve_noise().unwrap(), ("perlin", None));
    opts.noise = Some(NoiseMode::Tectonic);
    assert_eq!(opts.resolve_noise().unwrap(), ("tectonic", Some(DEFAULT_BPP)));
    opts.tectonic_bpp = Some(2.5);
    assert_eq!(opts.resolve_noise().unwrap(), ("tectonic", Some(2.5)));
    opts.noise = Some(NoiseMode::Perlin);
    assert!(opts.resolve_noise().is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
