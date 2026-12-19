#include <QApplication>
#include <QAudioOutput>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QLabel>
#include <QLineEdit>
#include <QMediaPlayer>
#include <QPlainTextEdit>
#include <QProcess>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QSpinBox>
#include <QStandardPaths>
#include <QStringList>
#include <QTextEdit>
#include <QVBoxLayout>
#include <QUrl>
#include <QWidget>

namespace {

enum class ProcessAction {
    None,
    InspectModel,
    Generate,
};

class Workbench final : public QWidget {
public:
    Workbench()
        : player_(),
          audio_output_(),
          process_() {
        setWindowTitle("Pocket TTS Manual Workbench");
        resize(900, 980);

        auto* content = new QWidget;
        auto* content_layout = new QVBoxLayout(content);
        addInputGroup(content_layout);
        addGenerationGroup(content_layout);
        addAdvancedGroup(content_layout);
        addActions(content_layout);
        addOutput(content_layout);

        auto* scroll = new QScrollArea;
        scroll->setWidgetResizable(true);
        scroll->setWidget(content);
        auto* root = new QVBoxLayout(this);
        root->addWidget(scroll);

        audio_output_.setVolume(0.8f);
        player_.setAudioOutput(&audio_output_);
        connect(
            &player_,
            &QMediaPlayer::errorOccurred,
            this,
            [this](QMediaPlayer::Error, const QString& error) {
                status_->setText("Playback failed: " + error);
            });
        connect(
            &process_,
            &QProcess::readyReadStandardOutput,
            this,
            [this]() {
                process_stdout_ += QString::fromUtf8(process_.readAllStandardOutput());
            });
        connect(
            &process_,
            &QProcess::readyReadStandardError,
            this,
            [this]() {
                process_stderr_ += QString::fromUtf8(process_.readAllStandardError());
            });
        connect(
            &process_,
            &QProcess::finished,
            this,
            [this](int exit_code, QProcess::ExitStatus) {
                finishProcess(exit_code);
            });
        connect(
            &process_,
            &QProcess::errorOccurred,
            this,
            [this](QProcess::ProcessError error) {
                if (error == QProcess::FailedToStart) {
                    finishProcess(-1);
                }
            });
        connect(
            voice_mode_,
            &QComboBox::currentTextChanged,
            this,
            [this]() { updateVoiceMode(); });

        restoreSettings();
        updateVoiceMode();
    }

    ~Workbench() override {
        saveSettings();
    }

private:
    void addInputGroup(QVBoxLayout* layout) {
        auto* group = new QGroupBox("Inputs and output");
        auto* form = new QFormLayout(group);

        generator_path_ = new QLineEdit;
        model_path_ = new QLineEdit;
        tokenizer_path_ = new QLineEdit;
        voice_path_ = new QLineEdit;
        output_path_ = new QLineEdit;
        save_voice_path_ = new QLineEdit;
        voice_mode_ = new QComboBox;
        voice_mode_->addItem("Preset voice state", "preset");
        voice_mode_->addItem("Clone from reference WAV", "clone");
        text_ = new QTextEdit;
        text_->setPlaceholderText("Text to synthesize");
        text_->setMaximumHeight(100);

        addFileField(form, "Generator executable", generator_path_, "Executables (*)");
        addFileField(form, "GGUF model", model_path_, "GGUF models (*.gguf)");
        addFileField(
            form,
            "Tokenizer",
            tokenizer_path_,
            "Tokenizer files (tokenizer.model tokenizer.json *.model *.json)");
        form->addRow("Voice input", voice_mode_);
        addFileField(
            form,
            "Voice state / reference WAV",
            voice_path_,
            "Voice states (*.safetensors);;WAV audio (*.wav)");
        addFileField(
            form,
            "Save cloned voice (optional)",
            save_voice_path_,
            "Voice states (*.safetensors)",
            true);
        form->addRow("Text", text_);
        addFileField(form, "Output WAV", output_path_, "WAV audio (*.wav)", true);
        layout->addWidget(group);
    }

    void addGenerationGroup(QVBoxLayout* layout) {
        auto* group = new QGroupBox("Generation settings");
        auto* form = new QFormLayout(group);

        backend_ = new QComboBox;
        backend_->addItem("CPU", "cpu");
#ifdef POCKET_TTS_MANUAL_HAS_CUDA
        backend_->addItem("CUDA", "cuda");
#endif
#ifdef POCKET_TTS_MANUAL_HAS_METAL
        backend_->addItem("Metal", "metal");
#endif
#ifdef POCKET_TTS_MANUAL_HAS_VULKAN
        backend_->addItem("Vulkan", "vulkan");
#endif

        temperature_ = makeDoubleSpinBox(0.0, 10.0, 0.05, 0.3);
        eos_threshold_ = makeDoubleSpinBox(-100.0, 100.0, 0.1, -4.0);
        use_model_eos_ = new QCheckBox("Use model default");
        use_model_eos_->setChecked(true);
        eos_threshold_->setEnabled(false);
        connect(use_model_eos_, &QCheckBox::toggled, eos_threshold_, &QWidget::setDisabled);
        auto* eos_row = new QWidget;
        auto* eos_layout = new QHBoxLayout(eos_row);
        eos_layout->setContentsMargins(0, 0, 0, 0);
        eos_layout->addWidget(eos_threshold_);
        eos_layout->addWidget(use_model_eos_);

        seed_ = new QLineEdit("0");
        threads_ = makeSpinBox(0, 256, 0);
        max_frames_ = makeSpinBox(1, 1000000, 2048);
        max_tokens_ = makeSpinBox(1, 100000, 50);
        sampler_steps_ = makeSpinBox(1, 1000, 1);
        decoder_batch_frames_ = makeSpinBox(1, 8, 1);
        language_ = new QLineEdit;
        language_->setPlaceholderText("Use model metadata");

        form->addRow("Compute backend", backend_);
        form->addRow("Temperature", temperature_);
        form->addRow("EOS threshold", eos_row);
        form->addRow("Seed", seed_);
        form->addRow("CPU threads (0 = runtime default)", threads_);
        form->addRow("Maximum frames", max_frames_);
        form->addRow("Maximum tokens", max_tokens_);
        form->addRow("Sampler decode steps", sampler_steps_);
        form->addRow("Decoder batch frames", decoder_batch_frames_);
        form->addRow("Language profile", language_);
        layout->addWidget(group);
    }

    void addAdvancedGroup(QVBoxLayout* layout) {
        auto* group = new QGroupBox("Advanced and diagnostic options");
        auto* form = new QFormLayout(group);

        clean_voice_prompt_ = new QCheckBox("Apply enhanced voice-prompt conditioning");
        resample_voice_ = new QCheckBox("Resample reference voice to model rate");
        max_voice_seconds_ = new QLineEdit;
        max_voice_seconds_->setPlaceholderText("Disabled");
        noise_clamp_ = new QLineEdit;
        noise_clamp_->setPlaceholderText("Disabled");
        frames_after_eos_ = new QLineEdit;
        frames_after_eos_->setPlaceholderText("Use engine default");
        remove_semicolons_ = new QCheckBox("Remove semicolons");
        no_terminal_punctuation_ = new QCheckBox("Do not append terminal punctuation");
        no_capitalize_ = new QCheckBox("Do not capitalize the first letter");
        pad_short_prompts_ = new QCheckBox("Pad short prompts");
        teacher_force_ = new QCheckBox("Teacher-force previous chunk");
        pipeline_ = new QCheckBox("Pipeline CPU generation");
        stream_ = new QCheckBox("Use streaming generation session");
        capture_flow_prompt_ = new QCheckBox("Capture Flow prompt activations");
        capture_flow_sampler_ = new QCheckBox("Capture Flow sampler activations");
        capture_mimi_transformer_ =
            new QCheckBox("Capture Mimi transformer activations");

        form->addRow(clean_voice_prompt_);
        form->addRow(resample_voice_);
        form->addRow("Maximum reference voice duration (seconds)", max_voice_seconds_);
        form->addRow("Noise clamp", noise_clamp_);
        form->addRow("Frames after EOS", frames_after_eos_);
        form->addRow(remove_semicolons_);
        form->addRow(no_terminal_punctuation_);
        form->addRow(no_capitalize_);
        form->addRow(pad_short_prompts_);
        form->addRow(teacher_force_);
        form->addRow(pipeline_);
        form->addRow(stream_);
        form->addRow(capture_flow_prompt_);
        form->addRow(capture_flow_sampler_);
        form->addRow(capture_mimi_transformer_);
        layout->addWidget(group);
    }

    void addActions(QVBoxLayout* layout) {
        auto* buttons = new QHBoxLayout;
        inspect_button_ = new QPushButton("Inspect model");
        generate_button_ = new QPushButton("Generate WAV");
        play_button_ = new QPushButton("Play output");
        play_button_->setEnabled(false);
        buttons->addWidget(inspect_button_);
        buttons->addWidget(generate_button_);
        buttons->addWidget(play_button_);
        layout->addLayout(buttons);

        status_ = new QLabel("Choose model files, voice input, and settings.");
        status_->setWordWrap(true);
        layout->addWidget(status_);

        connect(inspect_button_, &QPushButton::clicked, this, [this]() {
            QString error;
            if (!validateInputs(false, error)) {
                status_->setText(error);
                return;
            }
            QStringList arguments{
                "--model", model_path_->text(),
                "--tokenizer", tokenizer_path_->text(),
                "--backend", backend_->currentData().toString(),
                "--model-info", "--json"};
            startProcess(ProcessAction::InspectModel, arguments);
        });
        connect(generate_button_, &QPushButton::clicked, this, [this]() {
            QString error;
            if (!validateInputs(true, error)) {
                status_->setText(error);
                return;
            }
            startProcess(ProcessAction::Generate, generationArguments());
        });
        connect(play_button_, &QPushButton::clicked, this, [this]() {
            const QFileInfo output(last_generated_output_path_);
            if (!output.isFile()) {
                status_->setText("Generated WAV does not exist: " + output.filePath());
                return;
            }
            player_.setSource(QUrl::fromLocalFile(output.absoluteFilePath()));
            player_.play();
        });
    }

    void addOutput(QVBoxLayout* layout) {
        output_ = new QPlainTextEdit;
        output_->setReadOnly(true);
        output_->setPlaceholderText(
            "Model metadata, engine timings, and errors appear here.");
        output_->setMaximumBlockCount(2000);
        layout->addWidget(output_);
    }

    static QSpinBox* makeSpinBox(int minimum, int maximum, int value) {
        auto* box = new QSpinBox;
        box->setRange(minimum, maximum);
        box->setValue(value);
        return box;
    }

    static QDoubleSpinBox* makeDoubleSpinBox(
        double minimum,
        double maximum,
        double step,
        double value) {
        auto* box = new QDoubleSpinBox;
        box->setRange(minimum, maximum);
        box->setSingleStep(step);
        box->setDecimals(3);
        box->setValue(value);
        return box;
    }

    void addFileField(
        QFormLayout* form,
        const QString& label,
        QLineEdit* field,
        const QString& filter,
        bool save = false) {
        auto* row = new QWidget;
        auto* row_layout = new QHBoxLayout(row);
        row_layout->setContentsMargins(0, 0, 0, 0);
        auto* browse = new QPushButton("Browse...");
        row_layout->addWidget(field, 1);
        row_layout->addWidget(browse);
        connect(browse, &QPushButton::clicked, this, [this, field, filter, save]() {
            const QString current = field->text();
            const QString directory = current.isEmpty()
                ? QSettings().value("lastDirectory").toString()
                : QFileInfo(current).absolutePath();
            const QString selected = save
                ? QFileDialog::getSaveFileName(this, "Select output file", current, filter)
                : QFileDialog::getOpenFileName(this, "Select input file", directory, filter);
            if (!selected.isEmpty()) {
                field->setText(selected);
                QSettings().setValue("lastDirectory", QFileInfo(selected).absolutePath());
            }
        });
        form->addRow(label, row);
    }

    void updateVoiceMode() {
        const bool clone = voice_mode_->currentData().toString() == "clone";
        save_voice_path_->setEnabled(clone);
        clean_voice_prompt_->setEnabled(clone);
        resample_voice_->setEnabled(clone);
        max_voice_seconds_->setEnabled(clone);
    }

    bool validateInputs(bool generation, QString& error) const {
        if (generator_path_->text().isEmpty() ||
            !QFileInfo(generator_path_->text()).isFile()) {
            error = "Select a valid pocket-tts-generate executable.";
            return false;
        }
        if (model_path_->text().isEmpty() ||
            !QFileInfo(model_path_->text()).isFile()) {
            error = "Select an existing GGUF model.";
            return false;
        }
        if (tokenizer_path_->text().isEmpty() ||
            !QFileInfo(tokenizer_path_->text()).isFile()) {
            error = "Select an existing tokenizer file.";
            return false;
        }
        if (generation &&
            (voice_path_->text().isEmpty() ||
             !QFileInfo(voice_path_->text()).isFile())) {
            error = "Select an existing voice state or reference WAV.";
            return false;
        }
        if (generation && text_->toPlainText().trimmed().isEmpty()) {
            error = "Enter text to synthesize.";
            return false;
        }
        if (generation && output_path_->text().isEmpty()) {
            error = "Choose an output WAV path.";
            return false;
        }
        return true;
    }

    QStringList generationArguments() const {
        QStringList arguments{
            "--model", model_path_->text(),
            "--tokenizer", tokenizer_path_->text(),
            "--backend", backend_->currentData().toString(),
            "--text", text_->toPlainText(),
            "--output", output_path_->text(),
            "--temperature", QString::number(temperature_->value(), 'g', 8),
            "--seed", seed_->text(),
            "--threads", QString::number(threads_->value()),
            "--max-frames", QString::number(max_frames_->value()),
            "--max-tokens", QString::number(max_tokens_->value()),
            "--sampler-decode-steps", QString::number(sampler_steps_->value()),
            "--decoder-batch-frames", QString::number(decoder_batch_frames_->value()),
            "--json"};

        if (voice_mode_->currentData().toString() == "clone") {
            arguments << "--clone-voice" << voice_path_->text();
            if (!save_voice_path_->text().isEmpty()) {
                arguments << "--save-voice" << save_voice_path_->text();
            }
            if (clean_voice_prompt_->isChecked()) {
                arguments << "--clean-voice-prompt";
            }
            if (resample_voice_->isChecked()) {
                arguments << "--resample-voice";
            }
            appendOptional(arguments, "--max-voice-seconds", max_voice_seconds_);
        } else {
            arguments << "--voice" << voice_path_->text();
        }
        if (!use_model_eos_->isChecked()) {
            arguments << "--eos-threshold"
                      << QString::number(eos_threshold_->value(), 'g', 8);
        }
        if (!language_->text().isEmpty()) {
            arguments << "--language" << language_->text();
        }
        appendOptional(arguments, "--noise-clamp", noise_clamp_);
        appendOptional(arguments, "--frames-after-eos", frames_after_eos_);
        appendFlag(arguments, remove_semicolons_, "--remove-semicolons");
        appendFlag(arguments, no_terminal_punctuation_, "--no-terminal-punctuation");
        appendFlag(arguments, no_capitalize_, "--no-capitalize-first-letter");
        appendFlag(arguments, pad_short_prompts_, "--pad-short-prompts");
        appendFlag(arguments, teacher_force_, "--teacher-force-previous-chunk");
        appendFlag(arguments, pipeline_, "--pipeline");
        appendFlag(arguments, stream_, "--stream");
        appendFlag(arguments, capture_flow_prompt_, "--capture-flow-prompt");
        appendFlag(arguments, capture_flow_sampler_, "--capture-flow-sampler");
        appendFlag(
            arguments, capture_mimi_transformer_, "--capture-mimi-transformer");
        return arguments;
    }

    static void appendFlag(
        QStringList& arguments,
        const QCheckBox* control,
        const QString& flag) {
        if (control->isChecked()) {
            arguments << flag;
        }
    }

    static void appendOptional(
        QStringList& arguments,
        const QString& flag,
        const QLineEdit* control) {
        if (!control->text().trimmed().isEmpty()) {
            arguments << flag << control->text().trimmed();
        }
    }

    void startProcess(ProcessAction action, const QStringList& arguments) {
        if (process_.state() != QProcess::NotRunning) {
            status_->setText("The generator is already running.");
            return;
        }
        process_stdout_.clear();
        process_stderr_.clear();
        current_action_ = action;
        if (action == ProcessAction::Generate) {
            last_generated_output_path_ = output_path_->text();
        }
        output_->clear();
        play_button_->setEnabled(false);
        inspect_button_->setEnabled(false);
        generate_button_->setEnabled(false);
        status_->setText(
            action == ProcessAction::InspectModel
                ? "Loading model metadata..."
                : "Loading model and generating audio...");
        process_.setProgram(generator_path_->text());
        process_.setArguments(arguments);
        process_.setWorkingDirectory(QFileInfo(generator_path_->text()).absolutePath());
        process_.start();
    }

    void finishProcess(int exit_code) {
        if (current_action_ == ProcessAction::None) {
            return;
        }
        process_stdout_ += QString::fromUtf8(process_.readAllStandardOutput());
        process_stderr_ += QString::fromUtf8(process_.readAllStandardError());
        inspect_button_->setEnabled(true);
        generate_button_->setEnabled(true);

        if (exit_code != 0) {
            const QString error = process_stderr_.trimmed().isEmpty()
                ? process_.errorString()
                : process_stderr_.trimmed();
            output_->setPlainText(error);
            status_->setText(
                "Generator failed (exit code " + QString::number(exit_code) + ").");
            current_action_ = ProcessAction::None;
            return;
        }

        QJsonParseError parse_error{};
        const QJsonDocument document = QJsonDocument::fromJson(
            process_stdout_.trimmed().toUtf8(), &parse_error);
        if (document.isNull()) {
            output_->setPlainText(process_stdout_ + "\n" + process_stderr_);
            status_->setText(
                "The generator succeeded but returned invalid JSON: " +
                parse_error.errorString());
            current_action_ = ProcessAction::None;
            return;
        }

        output_->setPlainText(
            QString::fromUtf8(document.toJson(QJsonDocument::Indented)));
        if (!process_stderr_.trimmed().isEmpty()) {
            output_->appendPlainText("\nWarnings:\n" + process_stderr_.trimmed());
        }
        const QJsonObject result = document.object();
        if (current_action_ == ProcessAction::InspectModel) {
            status_->setText(
                "Model: " + result.value("model_name").toString() +
                " | architecture: " + result.value("architecture").toString() +
                " | backend: " + result.value("ggml_backend").toString());
        } else if (current_action_ == ProcessAction::Generate) {
            status_->setText(
                "Generation complete | backend: " +
                result.value("ggml_backend").toString() +
                " | frames: " +
                QString::number(result.value("frames_generated").toInteger()) +
                " | total seconds: " +
                QString::number(
                    result.value("total_generation_seconds").toDouble(), 'f', 3));
            play_button_->setEnabled(
                QFileInfo(last_generated_output_path_).isFile());
        }
        current_action_ = ProcessAction::None;
    }

    void restoreSettings() {
        QSettings settings;
        generator_path_->setText(settings.value("generator").toString());
        model_path_->setText(settings.value("model").toString());
        tokenizer_path_->setText(settings.value("tokenizer").toString());
        voice_path_->setText(settings.value("voice").toString());
        save_voice_path_->setText(settings.value("saveVoice").toString());
        output_path_->setText(settings.value("output").toString());
        text_->setPlainText(settings.value("text").toString());
        const QString backend = settings.value("backend", "cpu").toString();
        const int backend_index = backend_->findData(backend);
        if (backend_index >= 0) {
            backend_->setCurrentIndex(backend_index);
        }
        const QString voice_mode = settings.value("voiceMode", "preset").toString();
        const int voice_mode_index = voice_mode_->findData(voice_mode);
        if (voice_mode_index >= 0) {
            voice_mode_->setCurrentIndex(voice_mode_index);
        }
        if (output_path_->text().isEmpty()) {
            QString directory =
                QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation);
            if (directory.isEmpty()) {
                directory = QDir::homePath();
            }
            output_path_->setText(QDir(directory).filePath("pocket-tts-manual.wav"));
        }
        QString executable = "pocket-tts-generate";
#ifdef Q_OS_WIN
        executable += ".exe";
#endif
        if (generator_path_->text().isEmpty()) {
            generator_path_->setText(
                QDir(QCoreApplication::applicationDirPath()).filePath(executable));
        }
    }

    void saveSettings() const {
        QSettings settings;
        settings.setValue("generator", generator_path_->text());
        settings.setValue("model", model_path_->text());
        settings.setValue("tokenizer", tokenizer_path_->text());
        settings.setValue("voice", voice_path_->text());
        settings.setValue("saveVoice", save_voice_path_->text());
        settings.setValue("output", output_path_->text());
        settings.setValue("text", text_->toPlainText());
        settings.setValue("backend", backend_->currentData());
        settings.setValue("voiceMode", voice_mode_->currentData());
    }

    QLineEdit* generator_path_ = nullptr;
    QLineEdit* model_path_ = nullptr;
    QLineEdit* tokenizer_path_ = nullptr;
    QLineEdit* voice_path_ = nullptr;
    QLineEdit* output_path_ = nullptr;
    QLineEdit* save_voice_path_ = nullptr;
    QComboBox* voice_mode_ = nullptr;
    QTextEdit* text_ = nullptr;
    QComboBox* backend_ = nullptr;
    QDoubleSpinBox* temperature_ = nullptr;
    QDoubleSpinBox* eos_threshold_ = nullptr;
    QCheckBox* use_model_eos_ = nullptr;
    QLineEdit* seed_ = nullptr;
    QSpinBox* threads_ = nullptr;
    QSpinBox* max_frames_ = nullptr;
    QSpinBox* max_tokens_ = nullptr;
    QSpinBox* sampler_steps_ = nullptr;
    QSpinBox* decoder_batch_frames_ = nullptr;
    QLineEdit* language_ = nullptr;
    QCheckBox* clean_voice_prompt_ = nullptr;
    QCheckBox* resample_voice_ = nullptr;
    QLineEdit* max_voice_seconds_ = nullptr;
    QLineEdit* noise_clamp_ = nullptr;
    QLineEdit* frames_after_eos_ = nullptr;
    QCheckBox* remove_semicolons_ = nullptr;
    QCheckBox* no_terminal_punctuation_ = nullptr;
    QCheckBox* no_capitalize_ = nullptr;
    QCheckBox* pad_short_prompts_ = nullptr;
    QCheckBox* teacher_force_ = nullptr;
    QCheckBox* pipeline_ = nullptr;
    QCheckBox* stream_ = nullptr;
    QCheckBox* capture_flow_prompt_ = nullptr;
    QCheckBox* capture_flow_sampler_ = nullptr;
    QCheckBox* capture_mimi_transformer_ = nullptr;
    QPushButton* inspect_button_ = nullptr;
    QPushButton* generate_button_ = nullptr;
    QPushButton* play_button_ = nullptr;
    QLabel* status_ = nullptr;
    QPlainTextEdit* output_ = nullptr;
    QMediaPlayer player_;
    QAudioOutput audio_output_;
    QProcess process_;
    QString process_stdout_;
    QString process_stderr_;
    QString last_generated_output_path_;
    ProcessAction current_action_ = ProcessAction::None;
};

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication::setOrganizationName("Strg-Alt-Entf-0x00");
    QCoreApplication::setApplicationName("Pocket TTS Manual Workbench");
    QApplication application(argc, argv);
    Workbench workbench;
    workbench.show();
    return application.exec();
}
