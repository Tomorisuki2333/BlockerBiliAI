package io.github.tomorisuki2333.blockerai.hook

import java.lang.reflect.Field
import java.lang.reflect.Method
import java.lang.reflect.Modifier
import java.util.concurrent.ConcurrentHashMap

internal object HostReflect {
    private val MISSING = Any()

    private val zeroArgMethods = ConcurrentHashMap<Class<*>, ConcurrentHashMap<String, Any>>()
    private val oneArgMethods = ConcurrentHashMap<Class<*>, ConcurrentHashMap<String, Any>>()
    private val listBackingFields = ConcurrentHashMap<Class<*>, Any>()
    private val kCountFields = ConcurrentHashMap<Class<*>, Any>()

    fun findClassOrNull(classLoader: ClassLoader, name: String): Class<*>? {
        return try {
            Class.forName(name, false, classLoader)
        } catch (_: Throwable) {
            null
        }
    }

    fun findMethodExact(clazz: Class<*>, name: String, vararg paramTypes: Class<*>): Method? {
        var current: Class<*>? = clazz
        while (current != null && current != Any::class.java) {
            try {
                return current.getDeclaredMethod(name, *paramTypes).apply { isAccessible = true }
            } catch (_: NoSuchMethodException) {
                current = current.superclass
            }
        }
        return null
    }

    fun callZeroArg(target: Any?, methodName: String): Any? {
        target ?: return null
        val clazz = target.javaClass
        val map = zeroArgMethods.computeIfAbsent(clazz) { ConcurrentHashMap() }
        val cached = map.computeIfAbsent(methodName) {
            findMethodExact(clazz, methodName) ?: MISSING
        }
        if (cached === MISSING) return null
        return try {
            (cached as Method).invoke(target)
        } catch (_: Throwable) {
            null
        }
    }

    fun callOneArg(target: Any?, methodName: String, paramType: Class<*>, arg: Any?): Boolean {
        target ?: return false
        val clazz = target.javaClass
        val key = "$methodName:${paramType.name}"
        val map = oneArgMethods.computeIfAbsent(clazz) { ConcurrentHashMap() }
        val cached = map.computeIfAbsent(key) {
            findMethodExact(clazz, methodName, paramType) ?: MISSING
        }
        if (cached === MISSING) return false
        return try {
            (cached as Method).invoke(target, arg)
            true
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * Resolves and caches the backing List field of a K* data class by matching reference identity
     * against the list returned by its unobfuscated getter (e.g. KMainListReply.getReplies()).
     */
    fun findBackingListField(container: Any, currentList: List<*>): Field? {
        val clazz = container.javaClass
        val cached = listBackingFields[clazz]
        if (cached is Field) {
            return cached
        }
        for (field in clazz.declaredFields) {
            if (Modifier.isStatic(field.modifiers)) continue
            if (!List::class.java.isAssignableFrom(field.type)) continue
            try {
                field.isAccessible = true
                if (field.get(container) === currentList) {
                    listBackingFields.putIfAbsent(clazz, field)
                    return field
                }
            } catch (_: Throwable) {
            }
        }
        return null
    }

    /**
     * Safely updates KReplyInfo's `count` primitive long field by verifying its current value matches
     * `expectedOldCount` before writing. Uses proto field order (10th non-static long field in KReplyInfo)
     * as the initial candidate and caches the verified Field.
     */
    fun updateKReplyCount(node: Any, expectedOldCount: Long, newCount: Long) {
        if (expectedOldCount == newCount) return
        val clazz = node.javaClass
        val cached = kCountFields[clazz]
        if (cached is Field) {
            runCatching {
                if (cached.getLong(node) == expectedOldCount) {
                    cached.setLong(node, newCount)
                }
            }
            return
        }
        if (cached === MISSING) return

        val longFields = clazz.declaredFields.filter {
            !Modifier.isStatic(it.modifiers) && it.type == Long::class.javaPrimitiveType
        }
        // Named field first (in case unobfuscated), otherwise 10th long field (KReplyInfo: id,oid,type,mid,root,parent,dialog,like,ctime,count)
        val candidate = longFields.firstOrNull { it.name == "count" || it.name == "count_" }
            ?: longFields.getOrNull(9)
        if (candidate == null) {
            kCountFields.putIfAbsent(clazz, MISSING)
            return
        }
        runCatching {
            candidate.isAccessible = true
            if (candidate.getLong(node) == expectedOldCount) {
                candidate.setLong(node, newCount)
                kCountFields.putIfAbsent(clazz, candidate)
            }
        }
    }
}
