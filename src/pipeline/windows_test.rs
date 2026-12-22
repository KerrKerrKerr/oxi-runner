#[test]
fn absolute_blend_survives_eviction_and_negative_crossings() {
    let r=Rect::checked(-33,-17,48,49).unwrap();
    let part=Rect::checked(-2,-3,19,17).unwrap();
    for layer in [Layer::Coarse,Layer::Init,Layer::Residual] {
        let mut cache=Cache::new(layer.len()*4);
        let mut pinned=Windows::new(layer);
        for key in layer.keys(r) {
            let tile=vec![(key.0*5+key.1) as f32;layer.len()];
            pinned.insert(key,cache.put(layer,key,tile));
        }
        assert_eq!(cache.items.len(),1);
        let full=pinned.stitch(r);
        let crop=pinned.stitch(part);
        for i in 0..part.h {
            let p=(i+31)*r.w+14;
            assert_eq!(full.data[p..p+part.w],crop.data[i*part.w..(i+1)*part.w]);
        }
        assert!(crop.data.iter().all(|x|x.is_finite()));
    }
}

#[test]
fn stride_edges_include_partial_windows_only() {
    let keys=|a,b|Layer::Residual.keys(Rect::checked(a,a,b,b).unwrap()).collect::<Vec<_>>();
    assert_eq!(keys(-256,0),vec![(-1,-1)]);
    assert_eq!(keys(0,1),vec![(-1,-1),(-1,0),(0,-1),(0,0)]);
    assert_eq!(keys(128,384),vec![(0,0)]);
}
