// Live test only. Link against the deployed llama.cpp fork. No context,
// backend initialization, model tensor loading or generation is needed.
#include "parsers/parsers.h"
#include <iostream>
#include <cstdlib>

static json parse(const common_chat_parser_params & parser, const common_chat_msg & initial,
                  const std::string & text, bool partial) {
    auto msg = common_chat_parse(common_chat_input(text), partial, parser);
    // common_chat_session seeds its diff with the parsed generation prompt.
    auto suffix = [](const std::string & value, const std::string & prefix) {
        if (value.compare(0, prefix.size(), prefix)) throw std::runtime_error("prefill changed");
        return value.substr(prefix.size());
    };
    json calls = json::array();
    for (const auto & call : msg.tool_calls) {
        calls.push_back(json{{"name", call.name}, {"arguments", call.arguments}});
    }
    return json{{"content", suffix(msg.content, initial.content)},
                {"reasoning_content", suffix(msg.reasoning_content, initial.reasoning_content)},
                {"calls", calls}};
}

int main(int argc, char ** argv) {
    const char * cuda = std::getenv("CUDA_VISIBLE_DEVICES");
    if (argc != 2 || !cuda || *cuda) return 1;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto vocab = llama_model_get_vocab(model);
    common_chat_template tmpl(llama_model_chat_template(model, nullptr), "<s>", "</s>");
    auto encode = [&](const std::string & s, bool special) {
        std::vector<llama_token> ids(s.size()+1);
        auto count = llama_tokenize(vocab, s.data(), s.size(), ids.data(), ids.size(), false, special);
        if (count < 0) throw std::runtime_error("llama_tokenize failed");
        ids.resize(count);
        return ids;
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        auto input = json::parse(line);
        json result;
        if (input.is_string()) {
            auto text = input.get<std::string>();
            result = json{{"ids", encode(text, true)}, {"literal", encode(text, false)}};
        } else {
            autoparser::generation_params opts;
            opts.messages = input.at("messages");
            for (auto key : {"reasoning_effort", "response_format", "json_schema"}) {
                if (input.contains(key)) opts.extra_context[key] = input.at(key);
            }
            if (input.contains("tools")) opts.tools = input.at("tools");
            if (input.contains("json_schema")) opts.json_schema = input.at("json_schema");
            if (input.value("tool_choice", "") == "none") opts.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
            if (input.value("tool_choice", "") == "required") opts.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
            opts.parallel_tool_calls = input.value("parallel_tool_calls", true);
            if (!input.value("extract_reasoning", true)) opts.reasoning_format = COMMON_REASONING_FORMAT_NONE;
            if (input.contains("transcript")) {
                if (input.value("continue_final_message", "") == "content") {
                    opts.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
                    opts.continue_msg = common_chat_msgs_parse_oaicompat(opts.messages).back();
                    opts.messages.erase(opts.messages.size() - 1);
                }
                auto cp = common_chat_params_init_ministral_3(tmpl, opts);
                common_chat_parser_params parser(cp);
                parser.parser = std::move(cp.parser);
                auto text = input.at("transcript").get<std::string>();
                common_chat_msg initial;
                if (opts.has_continuation()) {
                    initial = common_chat_parse(common_chat_input(""), true, parser);
                }
                result = parse(parser, initial, text, false);
                if (opts.has_continuation()) result["prompt"] = cp.prompt.str();
                auto prefixes = json::array();
                for (size_t i = 1; i <= text.size(); ++i) {
                    if (i < text.size() && (text[i] & 0xc0) == 0x80) continue;
                    prefixes.push_back(parse(parser, initial, text.substr(0, i), true));
                }
                result["prefixes"] = prefixes;
            } else {
                auto prompt = common_chat_template_direct_apply_impl(tmpl, opts, opts.messages);
                std::vector<llama_token> ids;
                if (input.value("chat_input_special", true)) {
                    ids = encode(prompt.str(), true);
                } else {
                    for (const auto & part : prompt.parts) {
                        const auto tokens = encode(part.text, !part.is_input());
                        ids.insert(ids.end(), tokens.begin(), tokens.end());
                    }
                }
                result = json{{"text", prompt.str()}, {"ids", ids}};
            }
        }
        std::cout << result.dump() << std::endl;
    }
    llama_model_free(model);
}
