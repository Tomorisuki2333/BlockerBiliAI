package com.bilibili.app.comment3.data.model

class CommentItem(
    @JvmField val a: Long,
    @JvmField val h: Any,
    @JvmField val i: Any
) {
    override fun toString(): String = "CommentItem(id=$a, header=$h, originalContent=$i)"
}
