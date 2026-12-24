use crate::{
    distance::BinaryQuantizedEuclidean,
    tests::{create_database, rng},
    Reader, Writer,
};

#[test]
fn write_and_retrieve_binary_quantized_vector() {
    let handle = create_database::<BinaryQuantizedEuclidean>();
    let mut wtxn = handle.env.write_txn().unwrap();
    let writer = Writer::new(handle.database, 0, 16);
    writer
        .add_item(
            &mut wtxn,
            0,
            &[
                -2.0, -1.0, 0.0, -0.1, 2.0, 2.0, -12.4, 21.2, -2.0, -1.0, 0.0, 1.0, 2.0, 2.0,
                -12.4, 21.2,
            ],
        )
        .unwrap();
    let vec = writer.item_vector(&wtxn, 0).unwrap().unwrap();
    insta::assert_debug_snapshot!(vec, @r###"
    [
        -1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
    ]
    "###);

    writer.builder(&mut rng()).n_trees(1).build(&mut wtxn).unwrap();
    wtxn.commit().unwrap();

    insta::assert_snapshot!(handle, @r#"
    ==================
    Dumping index 0
    Root: Metadata { dimensions: 16, items: RoaringBitmap<[0]>, roots: [0], distance: "binary quantized euclidean" }
    Version: Version { major: 0, minor: 7, patch: 0 }
    Tree 0: Descendants(Descendants { descendants: [0] })
    Item 0: Leaf(Leaf { header: NodeHeaderBinaryQuantizedEuclidean { bias: "0.0000" }, vector: [-1.0000, -1.0000, 1.0000, -1.0000, 1.0000, 1.0000, -1.0000, 1.0000, -1.0000, -1.0000, "other ..."] })
    "#);
}

// See https://github.com/meilisearch/arroy/issues/152
#[test]
fn iter_returns_vectors_with_the_index_dimensions() {
    let handle = create_database::<BinaryQuantizedEuclidean>();
    let mut wtxn = handle.env.write_txn().unwrap();
    // 100 is not a multiple of 64, so the binary quantized codec stores the vector padded to 128 bits.
    const DIMENSIONS: usize = 100;
    let writer = Writer::new(handle.database, 0, DIMENSIONS);
    let vector = [-0.5f32, 0.5].repeat(DIMENSIONS / 2);
    writer.add_item(&mut wtxn, 0, &vector).unwrap();
    writer.builder(&mut rng()).n_trees(1).build(&mut wtxn).unwrap();
    wtxn.commit().unwrap();

    let rtxn = handle.env.read_txn().unwrap();
    let expected: Vec<f32> =
        vector.iter().map(|x| if x.is_sign_positive() { 1.0 } else { -1.0 }).collect();

    let (item, stored) = writer.iter(&rtxn).unwrap().next().unwrap().unwrap();
    assert_eq!(item, 0);
    assert_eq!(stored.len(), DIMENSIONS);
    assert_eq!(stored, expected);

    let reader = Reader::open(&rtxn, 0, handle.database).unwrap();
    let (item, stored) = reader.iter(&rtxn).unwrap().next().unwrap().unwrap();
    assert_eq!(item, 0);
    assert_eq!(stored.len(), DIMENSIONS);
    assert_eq!(stored, expected);
}
