// A bucket is a LIFO stack of short, contiguous runs. Only its top block
// may be partial. Empty blocks move to a free list shared by all buckets.

const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct Head {
    block: u32,
    len: u32,
}

impl Head {
    pub const EMPTY: Self = Self {
        block: EMPTY,
        len: 0,
    };
}

#[derive(Clone, Copy)]
struct Block<T, const B: usize> {
    items: [T; B],
    next: u32,
}

pub(super) struct Pool<T, const B: usize = 32> {
    blocks: Vec<Block<T, B>>,
    free: u32,
}

impl<T: Copy, const B: usize> Pool<T, B> {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            free: EMPTY,
        }
    }

    #[inline]
    pub fn push(&mut self, head: &mut Head, item: T) {
        if head.len == 0 || head.len as usize == B {
            let block = if self.free != EMPTY {
                let index = self.free;
                let block = &mut self.blocks[index as usize];
                self.free = block.next;
                block.next = head.block;
                index
            } else {
                let index = self.blocks.len();
                if index == self.blocks.capacity() {
                    self.blocks.reserve_exact((index / 4).max(1));
                }
                self.blocks.push(Block {
                    items: [item; B],
                    next: head.block,
                });
                index as u32
            };
            *head = Head { block, len: 0 };
        }
        self.blocks[head.block as usize].items[head.len as usize] = item;
        head.len += 1;
    }

    #[inline]
    fn recycle(&mut self, head: &mut Head) {
        let index = head.block;
        let block = &mut self.blocks[index as usize];
        *head = Head {
            block: block.next,
            len: if block.next == EMPTY { 0 } else { B as u32 },
        };
        block.next = self.free;
        self.free = index;
    }

    #[inline]
    pub fn pop(&mut self, head: &mut Head) -> Option<T> {
        if head.len == 0 {
            return None;
        }
        head.len -= 1;
        let item = self.blocks[head.block as usize].items[head.len as usize];
        if head.len == 0 {
            self.recycle(head);
        }
        Some(item)
    }

    #[inline]
    pub fn pop_singleton(&mut self, head: &mut Head) -> Option<T> {
        if head.len == 1 && self.blocks[head.block as usize].next == EMPTY {
            self.pop(head)
        } else {
            None
        }
    }

    #[inline]
    pub fn take_block(&mut self, head: &mut Head) -> Option<([T; B], usize)> {
        if head.len == 0 {
            return None;
        }
        let items = self.blocks[head.block as usize].items;
        let len = head.len as usize;
        self.recycle(head);
        Some((items, len))
    }

    pub fn storage_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<Block<T, B>>()
    }
}
