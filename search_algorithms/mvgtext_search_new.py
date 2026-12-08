import numpy as np
import torch
import nltk
import random
from collections import defaultdict
from textattack.goal_function_results import GoalFunctionResultStatus
from textattack.search_methods import SearchMethod
from textattack.shared import WordEmbedding

class MVGTextSearchNew(SearchMethod):

    # 消融1：beam_width=1, alpha=1
    def __init__(self, beam_width=5, alpha=5, gamma=15, stability_weight=0.2, **kwargs):
        super().__init__()
        for key, value in kwargs.items():
            setattr(self, key, value)

        self.beam_width = beam_width
        self.alpha = alpha  # 参与动量计算的对抗样本数量
        self.gamma = gamma  # 采样迭代步数
        self.stability_weight = stability_weight

        # 加载词嵌入 (参考 TextHoaxer)
        self.embedding = WordEmbedding.counterfitted_GLOVE_embedding()
        self.word2idx = self.embedding._word2index
        self.idx2word = self.embedding._index2word

        # 维护成功池和失败池
        self.success_pool = {}  # {text_string: score}
        self.fail_pool = set()

    def get_embedding(self, word):
        """获取单词向量，若不在词表中则返回零向量"""
        if word in self.word2idx:
            idx = self.word2idx[word]
            return np.array(self.embedding[idx])
        return np.zeros(300)

    def _get_index_order_random(self, initial_text):
        """获取符合词性要求的随机索引顺序"""
        pos_tags = nltk.pos_tag(initial_text.words)
        indices = []
        for i, (word, pos) in enumerate(pos_tags):
            if pos.startswith(('VB', 'NN', 'JJ', 'RB')) and len(word) > 2:
                indices.append(i)
        random.shuffle(indices)
        return indices[:self.max_iter_i]

    def _query_result_with_cache(self, attacked_text, initial_text):
        """
        检查 success_pool / fail_pool
        """
        # if attacked_text.text in self.success_pool:
        #     return self.success_pool[attacked_text.text], True
        # if attacked_text.text in self.fail_pool:
        #     return None, True
        if not attacked_text.text or attacked_text.text in self.success_pool or attacked_text.text in self.fail_pool:
            return None, True

        if self.use_constraint.get_sim_score(initial_text.text, attacked_text.text) < self.use_constraint.threshold:
            self.fail_pool.add(attacked_text.text)
            return None, False

        results, search_over = self.get_goal_results([attacked_text])
        res = results[0]

        if res.goal_status == GoalFunctionResultStatus.SUCCEEDED:
            self.success_pool[res.attacked_text.text] = res
        else:
            self.fail_pool.add(res.attacked_text.text)

        return res, False

    def _try_restore_one_round(self, best_result, initial_text):
        """
        对当前 best_result 做一次单轮换回：
        逐个把被替换词换回原词，每个位置只尝试一次。
        若换回后仍成功，则接受这个更简洁的对抗样本。
        """
        print(f"_try_restore_one_round_new:{best_result}")
        self.ceattack_logger.debug(f"_try_restore_one_round_new:{best_result}")
        if not best_result:
            return best_result

        cur_result = best_result
        cur_words = list(cur_result.attacked_text.words)
        origin_words = list(initial_text.words)

        candidate_at = None
        for idx in range(min(len(cur_words), len(origin_words))):
            if cur_words[idx] == origin_words[idx]:
                continue

            restored_words = list(cur_words)
            restored_words[idx] = origin_words[idx]

            candidate_at = cur_result.generate_new_attacked_text(restored_words)
            print(f"candidate_at_new:{candidate_at}")
            self.ceattack_logger.debug(f"candidate_at_new:{candidate_at}")

            res, _ = self._query_result_with_cache(candidate_at, initial_text)
            if res is not None and res.goal_status == GoalFunctionResultStatus.SUCCEEDED:
                cur_result = res
                cur_words = list(cur_result.attacked_text.words)

        return cur_result

    def _update_best_result(self, candidate_res, best_result, max_similarity, initial_text):
        """
        统一管理 best_result 更新逻辑：
        1) 先比较相似度；
        2) 若更新成功，立即执行一次单轮换回；
        3) 换回后重新计算相似度。
        """
        current_sim = self.use_constraint.get_sim_score(initial_text.text, candidate_res.attacked_text.text)
        if best_result is None or current_sim > max_similarity:
            best_result = candidate_res
            best_result = self._try_restore_one_round(best_result, initial_text)
            max_similarity = self.use_constraint.get_sim_score(
                initial_text.text, best_result.attacked_text.text
            )
        return best_result, max_similarity

    def _label_stability_entropy(self, pred_labels):
        if not pred_labels:
            return 0.0

        label_count = defaultdict(int)
        for y in pred_labels:
            label_count[y] += 1

        total = len(pred_labels)
        if total == 0:
            return 0.0

        probs = np.array([cnt / total for cnt in label_count.values()], dtype=np.float32)
        eps = 1e-12
        entropy = -np.sum(probs * np.log(probs + eps))
        max_entropy = np.log(max(self.n_classes, 2))

        return float(1.0 - entropy / (max_entropy + eps))

    def _label_stability_margin(self, pred_labels):
        if not pred_labels:
            return 0.0

        label_count = defaultdict(int)
        for y in pred_labels:
            label_count[y] += 1

        total = len(pred_labels)
        if total == 0:
            return 0.0

        freqs = sorted([cnt / total for cnt in label_count.values()], reverse=True)
        if len(freqs) == 1:
            return 1.0

        return float(freqs[0] - freqs[1])

    def _extract_pred_labels(self, result):
        if hasattr(result, "attacked_text") and hasattr(result.attacked_text, "attack_attrs"):
            pred_labels = result.attacked_text.attack_attrs.get("pred_labels", None)
            if pred_labels is not None:
                return pred_labels
        if hasattr(result, "pred_labels"):
            return result.pred_labels
        return []

    def _label_stability_factor(self, result):
        pred_labels = self._extract_pred_labels(result)
        if not pred_labels:
            return 0.0

        s_entropy = self._label_stability_entropy(pred_labels)
        s_margin = self._label_stability_margin(pred_labels)

        if s_entropy is None:
            s_entropy = 0.0
        if s_margin is None:
            s_margin = 0.0

        s_all = 0.5 * s_entropy + 0.5 * s_margin
        print(f"s_new:{s_all}")
        self.ceattack_logger.debug(f"s_new:{s_all}")

        return float(s_all)

    def _rank_score(self, result):
        stability_weight = getattr(self, "stability_weight", 0.2)

        score = getattr(result, "score", 0.0)
        if score is None:
            score = 0.0

        stability = self._label_stability_factor(result)
        if stability is None:
            stability = 0.0

        print(f"score:{score},stability_new:{stability_weight * stability}")
        self.ceattack_logger.debug(f"score:{score},stability_new:{stability_weight * stability}")

        return float(score + stability_weight * stability)


    def perform_search(self, initial_result):
        initial_text = initial_result.attacked_text
        index_order = self._get_index_order_random(initial_text)

        cur_result = initial_result
        best_result = None
        max_similarity = -float("inf")
        self.success_pool = {}

        # --- 阶段 1: 初始化 (Greedy Beam Search) ---
        beam = [initial_result]
        for idx in index_order:
            if self.goal_function.num_queries >= self.query_budget:
                break

            new_candidates = []
            for result in beam:
                transformed = self.get_transformations(
                    result.attacked_text,
                    original_text=initial_text,
                    indices_to_modify=[idx]
                )

                valid = [c for c in transformed if
                         self.use_constraint.get_sim_score(initial_text.text, c.text) >= self.use_constraint.threshold]

                if valid:
                    res_list, search_over = self.get_goal_results(valid)
                    for res in res_list:
                        new_candidates.append(res)
                        if res.goal_status == GoalFunctionResultStatus.SUCCEEDED:
                            self.success_pool[res.attacked_text.text] = res

                            current_sim = self.use_constraint.get_sim_score(initial_text.text, res.attacked_text.text)
                            if current_sim > max_similarity:
                                max_similarity = current_sim
                                best_result = res

            beam = sorted(new_candidates + beam, key=lambda x: -x.score)[:self.beam_width]
            if len(self.success_pool) >= self.alpha:
                break

        # --- 阶段 2: MVG 引导优化 ---
        if len(self.success_pool) >= 2:
            for _ in range(self.gamma):
                if self.goal_function.num_queries >= self.query_budget:
                    break

                # top_results = sorted(self.success_pool.values(), key=lambda x: -x.score)[:self.alpha]
                # top_results = sorted(self.success_pool.values(), key=lambda x: self._rank_score(x))[:self.alpha]
                top_results = sorted(
                    self.success_pool.values(),
                    key=lambda x: self._rank_score(x),
                    reverse=True
                )[:self.alpha]


                # 消融2：随机排序
                # top_results = random.sample(
                #     list(self.success_pool.values()),
                #     k=min(self.alpha, len(self.success_pool))
                # )

                current_best_res = top_results[0]
                new_words = list(current_best_res.attacked_text.words)

                for idx in index_order:
                    orig_vec = self.get_embedding(initial_text.words[idx])
                    group_vecs = [self.get_embedding(r.attacked_text.words[idx]) for r in top_results if
                                  idx < len(r.attacked_text.words)]

                    if not group_vecs: continue

                    mu = np.mean(group_vecs, axis=0) - orig_vec
                    sigma = np.std(group_vecs, axis=0) + 1e-6
                    u = np.random.uniform(0.5, 1.0)
                    best_noise = self.get_embedding(new_words[idx]) - orig_vec
                    refined_vec = orig_vec + (u * best_noise + (1 - u) * mu) + np.random.normal(0, 0.1 * sigma)

                    # 【解决报错的关键修改】：补全 original_text 参数
                    transformations = self.get_transformations(
                        current_best_res.attacked_text,
                        original_text=initial_text,
                        indices_to_modify=[idx]
                    )

                    if transformations:
                        best_cand = min(transformations,
                                        key=lambda c: np.linalg.norm(self.get_embedding(c.words[idx]) - refined_vec))
                        new_words[idx] = best_cand.words[idx]

                candidate_at = initial_text.generate_new_attacked_text(new_words)
                if self.use_constraint.get_sim_score(initial_text.text,
                                                     candidate_at.text) >= self.use_constraint.threshold:
                    # print(f"P2搜索：候选样本{candidate_at}，相似度高于阈值")
                    # self.ceattack_logger.debug(f"P2搜索：候选样本{candidate_at}，相似度高于阈值")


                    results, search_over = self.get_goal_results([candidate_at])
                    res = results[0]
                    if res.goal_status == GoalFunctionResultStatus.SUCCEEDED:
                        self.success_pool[res.attacked_text.text] = res

                        # current_sim = self.use_constraint.get_sim_score(initial_text.text, res.attacked_text.text)
                        # if current_sim > max_similarity:
                        #     max_similarity = current_sim
                        #     best_result = res

                    if res.goal_status == GoalFunctionResultStatus.SUCCEEDED:
                        self.success_pool[res.attacked_text.text] = res
                        best_result, max_similarity = self._update_best_result(
                            res, best_result, max_similarity, initial_text
                        )

        # --- 最终返回 ---
        # 参考你提供的结尾逻辑
        if best_result:
            return best_result
        else:
            # 如果从未成功，返回贪心过程中分数最高的 cur_result
            # 注意：此处 cur_result 应在阶段 1 迭代中更新，或直接使用 beam[0]
            return beam[0] if beam else initial_result

    @property
    def is_black_box(self):
        return True

    def extra_repr_keys(self):
        return ["beam_width"]
