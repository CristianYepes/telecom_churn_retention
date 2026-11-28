# References

Accessed on 2026-11-28. Every quote is verbatim. The numbering [n] matches the slides;
`src/slides.py` reads the first line of each entry to build the references slide and `report/references.txt`.

---

[1] Federal Communications Commission (2003). *Annual Report and Analysis of Competitive Market Conditions With Respect to Commercial Mobile Services, Eighth Report* (FCC 03-150), released July 14, 2003. https://webharvest.gov/peth04/20041015014016/http://hraunfoss.fcc.gov/edocs_public/attachmatch/FCC-03-150A1.pdf
- Accessed 2026-11-28. Verified against the original PDF text.
- Quote (para. 68): "Most carriers report churn rates between 1.5 percent and 3 percent per month."
  - Supports the range of π_r (real monthly churn) and the market slide.
- Quote (para. 68): "At current rates, more than 30 percent of subscribers change service providers each year."
- Quote (para. 69): "customers indicated cost and network quality as the main reasons for changing providers."
- Quote (footnote 219, UBS analyst): "One analyst argues subscriber growth is slowing due to the high cost of acquiring new customers"
  - Supports that acquiring customers costs more than keeping them.

[2] Federal Communications Commission (2014). *Annual Report and Analysis of Competitive Market Conditions With Respect to Mobile Wireless, Seventeenth Report* (DA 14-1862), released December 18, 2014. https://docs.fcc.gov/public/attachments/DA-14-1862A1.pdf
- Accessed 2026-11-28. Verified against the original PDF text.
- Quote (para. 122): "a provider conditioned the sale of a subsidized handset upon the consumer's agreement to purchase a multi-month wireless service subscription, typically for a minimum of one or two years"
  - Supports the main hypothesis: the 1–2 year contract with a subsidised handset.
- Quote (para. 28): "The average industry quarterly churn rates have ranged from 1.9 percent to 3.0 percent since 2010."

[3] Federal Communications Commission (2016). *Annual Report and Analysis of Competitive Market Conditions With Respect to Mobile Wireless, Nineteenth Report* (DA 16-1061), released September 23, 2016. https://apps.fcc.gov/edocs_public/attachmatch/DA-16-1061A1.pdf
- Accessed 2026-11-28. Verified against the original PDF text.
- Quote (para. 86): "In December 2015, AT&T announced the end of its term contracts and equipment subsidies."
- Quote (para. 86): "Verizon Wireless announced that it was also discontinuing annual service contracts."
- Supports that contracts were replaced by instalment plans: today the "end of cycle" is the end of paying off the phone.

[4] Verizon Communications (2025). *Verizon reports 3Q 2025 earnings* (Form 8-K, Exhibit 99), October 29, 2025. https://www.sec.gov/Archives/edgar/data/732712/000073271225000114/a2025q3exhibit99.htm
- Accessed 2026-11-28. Verified on the original page. Both sentences are verbatim (the margin carries footnote "2" and refers to the Consumer segment).
- Quote: "Segment EBITDA margin in third-quarter 2025 was 43.0 percent compared to 43.4 percent in third-quarter 2024."
  - Supports the margin assumption.
- Quote: "wireless retail postpaid phone churn was 0.91 percent."
  - Supports the low end of the π_r range (current contract churn).

[5] AT&T Inc. (2025). *AT&T Inc. Press Release, 2nd Quarter 2025* (Exhibit 99.1), Dallas, July 23, 2025. https://sec.gov/Archives/edgar/data/732717/000073271725000076/t-2qx2025exhibit991.htm
- Accessed 2026-11-28. Verified on the original page (Mobility table).
- Quote: "EBITDA Margin* 43.4 % 44.9 %"
  - Supports the margin assumption.
- Quote: "Postpaid Phone ARPU $ 57.04"

[6] Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI 2001)*, Seattle, pp. 973–978. https://ijcai.org/proceedings/2001/0133.pdf
- Accessed 2026-11-28. Verified against the original PDF text. The prose extracts cleanly; the formula symbols do not, so the equivalent odds formula is tested by check B1 with hand-computed cases.
- Quote: "The new theorem answers the question of how the predicted class membership probability of an example should change in response to a change in base rates."
- Quote: "It lets us use a classifier learned from a training set drawn from one probability distribution on a test set drawn from a different probability distribution."
- Supports the prior correction from the sample (50%) to real churn.

[7] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, pp. 3146–3154. https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf
- Accessed 2026-11-28. Verified through the NeurIPS proceedings index.
- Supports the model used.

[8] Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
- Accessed 2026-11-28. Verified through PubMed and Nature.
- Supports the per-customer drivers computed with TreeSHAP.

[9] Matsuo-Iwasawa Lab, The University of Tokyo (2026). *GCI World — Final Assignment: Practical Guide & Examples* (course material).
- Supports the method ideas taken from the guide: break-even, impact curve and an A/B pilot with a control group. Cited because the course requires citing any borrowed method.

[10] The Motley Fool (2026). *AT&T (T) Q2 2025 Earnings Call Transcript* (call held July 23, 2025), published April 22, 2026. https://www.fool.com/earnings/call-transcripts/2026/04/22/att-t-q2-2025-earnings-call-transcript/
- Accessed 2026-11-28. Verified on the original page. The phrase is in the call itself, not only in the summary.
- Quote: "reaching the end of device financing periods"
- Supports the main hypothesis in today's market: AT&T attributes its 2025 churn rise to the end of device financing.
