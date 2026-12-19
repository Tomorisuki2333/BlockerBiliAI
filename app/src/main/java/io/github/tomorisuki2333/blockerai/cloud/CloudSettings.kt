package io.github.tomorisuki2333.blockerai.cloud

data class CloudSettings(
    val syncEnabled: Boolean = true,
    val uploadEnabled: Boolean = false,
    val publicListUrl: String = DEFAULT_PUBLIC_LIST_URL,
    val intakeUrl: String = ""
) {
    fun normalized(): CloudSettings = copy(
        publicListUrl = publicListUrl.trim(),
        intakeUrl = intakeUrl.trim()
    )

    fun hasPublicListUrl(): Boolean = publicListUrl.startsWith("https://")
    fun hasIntakeUrl(): Boolean = intakeUrl.startsWith("https://")

    companion object {
        const val DEFAULT_PUBLIC_LIST_URL =
            "https://raw.githubusercontent.com/Tomorisuki2333/io.github.tomorisuki2333.blockerai/main/shared/uids.txt"
    }
}
