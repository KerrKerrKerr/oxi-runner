struct TestMap;
impl Terrain for TestMap {
    fn generate(&mut self, q: &Query) -> Result<Vec<u8>> {
        assert_eq!(q.shape(), (3, 5));
        assert_eq!((q.i1, q.j1, q.scale, q.seed), (-1, 4, 2, Some(u64::MAX)));
        Ok(vec![0; 270])
    }
}

#[test]
fn api_contract() {
    let response = route(
        &mut TestMap,
        "/terrain?i1=-1&j1=4&i2=2&j2=9&scale=2&seed=-1",
    )
    .unwrap();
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
                .any(|h| h.field.equiv(name) && h.value.as_str() == value)
        );
    }
    assert_eq!(route(&mut TestMap, "/health").unwrap().status_code().0, 200);
    for p in [
        "",
        "i1=0&j1=0&i2=1&j2=1&scale=0",
        "i1=1&j1=0&i2=1&j2=1",
        "i1=-2147483648&i2=2147483647&j1=0&j2=1",
    ] {
        assert_eq!(
            route(&mut TestMap, &format!("/terrain?{p}"))
                .unwrap()
                .status_code()
                .0,
            400
        );
    }
}
