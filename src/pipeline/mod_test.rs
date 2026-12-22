#[test]
fn base_features_match_upstream_mp_concat() {
    let fields=(0..96).map(|p|p as f32).collect::<Vec<_>>();
    let labels=latent_condition(&fields);
    for (p,expected) in [(0,-0.5364389),(16,0.1552422),(32,3.5321472),(33,-1.9376961),(34,-1.604122),(35,0.81346035),(36,0.5622888),(51,0.5622888),(57,-5.385165)] {
        assert!((labels[p]-expected).abs()<2e-6);
    }
    assert_eq!(&labels[52..57],&[0.;5]);
}

#[test]
fn tectonic_coordinates_follow_installed_game_wrapper() {
    let model=Conditioning::load(Path::new(""),Some(30./11.)).unwrap();
    let (_,field,labels)=model.inputs(12345,48,96);
    assert!((labels[0]+4.3820267).abs()<1e-6);
    for (c,target) in [0.4516584,1.2666172,-0.30158395,1.3949823,0.07025908].into_iter().enumerate() {
        assert!((field[c*4096+12*64+32]-target).abs()<3e-6);
    }
}
