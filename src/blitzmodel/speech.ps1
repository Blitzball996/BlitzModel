param(
    [ValidateSet("check", "listen")][string]$Mode = "check",
    [string]$Language = "zh-CN"
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$culture = [Globalization.CultureInfo]::GetCultureInfo($Language)
$engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($culture)
try {
    if ($Mode -eq "check") {
        $phrases = [string[]]@(
            (-join [char[]](0x4f60,0x597d)),
            (-join [char[]](0x505c,0x6b62)),
            (-join [char[]](0x7ee7,0x7eed))
        )
        $grammar = [System.Speech.Recognition.GrammarBuilder]::new()
        $grammar.Culture = $culture
        $grammar.Append([System.Speech.Recognition.Choices]::new($phrases))
        $engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($grammar))
        $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
        try {
            $voice = $synth.GetInstalledVoices($culture) | Select-Object -First 1
            $synth.SelectVoice($voice.VoiceInfo.Name)
            foreach ($phrase in $phrases) {
                $memory = [IO.MemoryStream]::new()
                try {
                    $synth.SetOutputToWaveStream($memory)
                    $synth.Speak($phrase)
                    $synth.SetOutputToNull()
                    $memory.Position = 0
                    $engine.SetInputToWaveStream($memory)
                    $watch = [Diagnostics.Stopwatch]::StartNew()
                    $answer = $engine.Recognize([TimeSpan]::FromSeconds(4))
                    $watch.Stop()
                    [Console]::WriteLine(([ordered]@{
                        expected=$phrase
                        heard=$answer.Text
                        matched=($answer.Text -eq $phrase)
                        recognition_ms=$watch.Elapsed.TotalMilliseconds
                    } | ConvertTo-Json -Compress))
                } finally {
                    $engine.SetInputToNull()
                    $memory.Dispose()
                }
            }
        } finally {
            $synth.Dispose()
        }
    } else {
        $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
        $engine.SetInputToDefaultAudioDevice()
        $detected = Register-ObjectEvent -InputObject $engine -EventName SpeechDetected -Action {
            [Console]::WriteLine('{"speech":true}')
        }
        try {
            while ($true) {
                $result = $engine.Recognize([TimeSpan]::FromSeconds(5))
                if ($null -ne $result) {
                    [Console]::WriteLine((@{text=$result.Text} | ConvertTo-Json -Compress))
                }
            }
        } finally {
            Unregister-Event -SourceIdentifier $detected.Name
        }
    }
} finally {
    $engine.Dispose()
}
