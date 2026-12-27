#[test]
fn nested_early_returns_charge_only_the_outer_elapsed_time() {
    let profile = RouteProfile::default();
    let mut outer = profile.scope("projection", 0);
    // Give each nested scope a measurable interval without sleeping.
    outer.started -= Duration::from_secs(3);
    for pixels in [12, 27] {
        let attempt = || -> Result<(), ()> {
            let mut child = profile.scope("bank_stages", pixels);
            child.started -= Duration::from_secs(1);
            Err(())
        };
        assert!(attempt().is_err());
    }
    let started = outer.started;
    let before = started.elapsed();
    drop(outer);
    let after = started.elapsed();
    let totals = profile.0.borrow();
    let children = &totals.phases["bank_stages"];
    assert_eq!((children.calls, children.pixels), (2, 39));
    assert!(children.wall >= Duration::from_secs(2));
    assert_eq!(
        totals.charged,
        totals.phases["projection"].wall + children.wall
    );
    assert!((before..=after).contains(&totals.charged));
}
