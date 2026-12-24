use heed::RoTxn;

use crate::distance::Distance;
use crate::internals::KeyCodec;
use crate::node::Leaf;
use crate::{Database, ItemId, Node, NodeCodec, Prefix, PrefixCodec, Result};

pub struct ItemIter<'t, D: Distance> {
    inner: heed::RoPrefix<'t, KeyCodec, NodeCodec<D>>,
    dimensions: usize,
}

impl<'t, D: Distance> ItemIter<'t, D> {
    pub(crate) fn new(
        database: Database<D>,
        index: u16,
        dimensions: usize,
        rtxn: &'t RoTxn,
    ) -> Result<Self> {
        let inner = database
            .remap_key_type::<PrefixCodec>()
            .prefix_iter(rtxn, &Prefix::item(index))?
            .remap_key_type::<KeyCodec>();
        Ok(ItemIter { inner, dimensions })
    }
}

impl<D: Distance> Iterator for ItemIter<'_, D> {
    // TODO think about exposing the UnalignedF32Slice type
    type Item = Result<(ItemId, Vec<f32>)>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some(Ok((key, node))) => match node {
                Node::Leaf(Leaf { header: _, vector }) => {
                    let mut vector = vector.to_vec();
                    // Binary quantized vectors are stored padded to a whole number of 64-bit words,
                    // so decoding them can return more values than the index has dimensions.
                    vector.truncate(self.dimensions);
                    Some(Ok((key.node.item, vector)))
                }
                Node::Descendants(_) | Node::SplitPlaneNormal(_) => None,
            },
            Some(Err(e)) => Some(Err(e.into())),
            None => None,
        }
    }
}
