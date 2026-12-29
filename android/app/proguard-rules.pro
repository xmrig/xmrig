# Keep JNI native bridge and listener callbacks intact
-keep class io.xogin.xmrig.android.nativeengine.XmrigNative { *; }
-keep interface io.xogin.xmrig.android.nativeengine.XmrigNative$Listener { *; }
-keep class * implements io.xogin.xmrig.android.nativeengine.XmrigNative$Listener { *; }

# Keep AIDL interfaces
-keep class io.xogin.xmrig.android.ipc.** { *; }

# Keep Kotlinx Serialization models
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class io.xogin.xmrig.android.data.model.**$$serializer { *; }
-keepclassmembers class io.xogin.xmrig.android.data.model.** {
    *** Companion;
}
-keepclasseswithmembers class io.xogin.xmrig.android.data.model.** {
    kotlinx.serialization.KSerializer serializer(...);
}
